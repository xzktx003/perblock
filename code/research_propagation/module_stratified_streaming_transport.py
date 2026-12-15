"""Bounded module-stratified proposal synthesis for cold-start transport.

This is a diagnostic successor to the global Top-H stream used by SCST.  It
keeps one bounded heap per projection family so a globally dominant family
cannot erase all alternatives before signed construction scoring is observed.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import time
from typing import Any, Mapping, Sequence

import torch

from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_ENDPOINTS_PER_SIGN,
    DEFAULT_GROUP_SIZE,
    PackedTransport,
    build_proposal_candidates_for_module,
    module_response_terms_from_tensors,
)
from research_propagation.select_nll_code_atoms import causal_shift_mean_nll
from research_propagation.root_lattice_code_transport import validate_transport_candidate
from research_propagation.streaming_dual_state_transport_synthesis import (
    _BoundedProposalHeap,
    _filter_base_conflicts,
    _base_coordinate_set,
)


PROTOCOL = "module_stratified_streaming_transport_v1"
FAMILIES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
FAMILY_CAPS = {
    "q_proj": 73,
    "k_proj": 73,
    "v_proj": 74,
    "o_proj": 73,
    "gate_proj": 73,
    "up_proj": 73,
    "down_proj": 73,
}


def _family(module_name: str) -> str | None:
    for family in FAMILIES:
        if module_name.endswith(family):
            return family
    return None


def _validate(candidate: PackedTransport, *, expected_group_size: int) -> None:
    if candidate.receiver_direction != 1 or candidate.supplier_direction != -1:
        raise ValueError("emitted proposals must use receiver +1 and supplier -1")
    if candidate.receiver_delta_bf16 + candidate.supplier_delta_bf16 != 0.0:
        raise ValueError("emitted proposal BF16 deltas must be exact zero-sum")
    if candidate.receiver_col // expected_group_size != candidate.group:
        raise ValueError("receiver column/group mismatch")
    if candidate.supplier_col // expected_group_size != candidate.group:
        raise ValueError("supplier column/group mismatch")
    validate_transport_candidate(
        replace(candidate.to_root_candidate(), fold_linear=(0.0,), fold_lowrank_features=((0.0,),))
    )


def collect_module_stratified_proposals(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    endpoints: int = DEFAULT_ENDPOINTS_PER_SIGN,
    per_module_cap: int = 16,
    global_cap: int = 512,
    allowed_suffixes: Sequence[str] = (),
    base_candidates: Sequence[PackedTransport] | None = None,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
) -> dict[str, Any]:
    """Collect a 512-entry bank with frozen near-uniform family quotas."""

    del allowed_suffixes
    if global_cap != sum(FAMILY_CAPS.values()):
        raise ValueError("global_cap must equal the frozen family-cap sum")
    if endpoints <= 0 or per_module_cap <= 0:
        raise ValueError("endpoints and per_module_cap must be positive")

    heaps = {family: _BoundedProposalHeap(cap) for family, cap in FAMILY_CAPS.items()}
    base_coordinates = _base_coordinate_set(base_candidates)
    eligible_modules = [name for name in modules if _family(name) is not None]
    visited_modules: list[str] = []
    rejects: dict[str, int] = {}
    generated_by_family = {family: 0 for family in FAMILIES}
    offered_by_family = {family: 0 for family in FAMILIES}
    local_peak = 0
    candidate_generated = 0
    base_conflict_rejected = 0
    handles = []
    started = time.perf_counter()

    def hook_for(name: str, module: torch.nn.Module):
        family = _family(name)
        assert family is not None

        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            activation_holder = [inputs[0].detach()]
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor):
                nonlocal base_conflict_rejected, candidate_generated, local_peak
                activations = activation_holder.pop()
                terms = module_response_terms_from_tensors(activations, gradient.detach())
                local, local_rejects = build_proposal_candidates_for_module(
                    module_name=name,
                    module=module,
                    terms=terms,
                    activations=activations,
                    endpoints_per_sign=int(endpoints),
                    max_module_candidates=int(per_module_cap),
                    expected_group_size=expected_group_size,
                )
                visited_modules.append(name)
                for key, value in local_rejects.items():
                    rejects[key] = rejects.get(key, 0) + int(value)
                local_peak = max(local_peak, len(local))
                candidate_generated += len(local)
                generated_by_family[family] += len(local)
                kept, conflicts = _filter_base_conflicts(local, base_coordinates)
                base_conflict_rejected += conflicts
                if conflicts:
                    rejects["base_coordinate_conflict"] = rejects.get("base_coordinate_conflict", 0) + conflicts
                for proposal in kept:
                    heaps[family].push(proposal)
                    offered_by_family[family] += 1
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name in eligible_modules:
            handles.append(modules[name].register_forward_hook(hook_for(name, modules[name])))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        loss = causal_shift_mean_nll(logits, ids)
        loss.backward()
        proposals = [candidate for family in FAMILIES for candidate in heaps[family].sorted_candidates()]
        if len(proposals) != global_cap:
            raise RuntimeError(f"stratified bank underfilled: {len(proposals)} != {global_cap}")
        for proposal in proposals:
            _validate(proposal, expected_group_size=expected_group_size)
        heap_peak = sum(heap.peak for heap in heaps.values())
        combined_peak = heap_peak + local_peak
        receipt = {
            "protocol": PROTOCOL,
            "loss": float(loss.detach().cpu()),
            "proposals": [proposal.to_dict() for proposal in proposals],
            "proposal_ids": [proposal.id for proposal in proposals],
            "rejects": dict(sorted(rejects.items())),
            "forward_passes": 1,
            "backward_passes": 1,
            "eligible_modules": eligible_modules,
            "visited_modules": visited_modules,
            "candidate_generated": candidate_generated,
            "base_coordinate_conflict_rejected": base_conflict_rejected,
            "heap_offered": sum(offered_by_family.values()),
            "candidate_examined": sum(offered_by_family.values()),
            "heap_peak": heap_peak,
            "local_peak": local_peak,
            "combined_peak": combined_peak,
            "combined_peak_bound": global_cap + int(per_module_cap),
            "combined_peak_bound_satisfied": combined_peak <= global_cap + int(per_module_cap),
            "global_cap": global_cap,
            "per_module_cap": int(per_module_cap),
            "base_coordinate_count": len(base_coordinates),
            "family_caps": FAMILY_CAPS,
            "generated_by_family": generated_by_family,
            "offered_by_family": offered_by_family,
            "emitted_by_family": {family: len(heaps[family].heap) for family in FAMILIES},
            "family_caps_sha256": hashlib.sha256(
                json.dumps(FAMILY_CAPS, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "timing_seconds": time.perf_counter() - started,
        }
        return receipt
    finally:
        for handle in handles:
            handle.remove()
