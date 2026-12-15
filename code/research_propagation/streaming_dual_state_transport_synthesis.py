"""Streaming dual-state-safe transport proposal synthesis.

This module wraps the existing AQCT per-module proposal builder with a bounded
global heap.  Each eligible module emits at most ``per_module_cap`` local
proposals inside its backward hook and those proposals are immediately streamed
into a deterministic top-``global_cap`` heap; no full module-proposal list is
kept.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq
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


DEFAULT_ALLOWED_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
)


@dataclass(frozen=True)
class _WorstFirstEntry:
    rank: tuple[float, str]
    candidate: PackedTransport

    def __lt__(self, other: "_WorstFirstEntry") -> bool:
        return self.rank > other.rank


class _BoundedProposalHeap:
    def __init__(self, cap: int) -> None:
        if int(cap) != cap or int(cap) <= 0:
            raise ValueError("global_cap must be a positive integer")
        self.cap = int(cap)
        self.heap: list[_WorstFirstEntry] = []
        self.offered = 0
        self.peak = 0

    def push(self, candidate: PackedTransport) -> None:
        self.offered += 1
        entry = _WorstFirstEntry(_proposal_rank(candidate), candidate)
        if len(self.heap) < self.cap:
            heapq.heappush(self.heap, entry)
        elif entry.rank < self.heap[0].rank:
            heapq.heapreplace(self.heap, entry)
        self.peak = max(self.peak, len(self.heap))

    def sorted_candidates(self) -> list[PackedTransport]:
        return [entry.candidate for entry in sorted(self.heap, key=lambda item: item.rank)]


def _proposal_rank(candidate: PackedTransport) -> tuple[float, str]:
    return (float(candidate.proposal_score), candidate.id)


def _module_allowed(name: str, allowed_suffixes: Sequence[str]) -> bool:
    return any(name.endswith(suffix) for suffix in allowed_suffixes)


def _candidate_coordinates(candidate: PackedTransport) -> tuple[tuple[str, int, int, int], tuple[str, int, int, int]]:
    return (
        (candidate.module, candidate.row, candidate.group, candidate.receiver_col),
        (candidate.module, candidate.row, candidate.group, candidate.supplier_col),
    )


def _base_coordinate_set(base_candidates: Sequence[PackedTransport] | None) -> set[tuple[str, int, int, int]]:
    result: set[tuple[str, int, int, int]] = set()
    for candidate in base_candidates or ():
        result.update(_candidate_coordinates(candidate))
    return result


def _filter_base_conflicts(
    proposals: Sequence[PackedTransport],
    base_coordinates: set[tuple[str, int, int, int]],
) -> tuple[list[PackedTransport], int]:
    if not base_coordinates:
        return list(proposals), 0
    kept = []
    rejected = 0
    for proposal in proposals:
        coords = _candidate_coordinates(proposal)
        if coords[0] in base_coordinates or coords[1] in base_coordinates:
            rejected += 1
            continue
        kept.append(proposal)
    return kept, rejected


def _validate_emitted_proposal(candidate: PackedTransport, *, expected_group_size: int) -> None:
    if candidate.receiver_direction != 1 or candidate.supplier_direction != -1:
        raise ValueError("emitted proposals must use receiver +1 and supplier -1")
    if candidate.receiver_delta_bf16 + candidate.supplier_delta_bf16 != 0.0:
        raise ValueError("emitted proposal BF16 deltas must be exact zero-sum")
    if candidate.receiver_col // expected_group_size != candidate.group:
        raise ValueError("emitted proposal receiver column/group mismatch")
    if candidate.supplier_col // expected_group_size != candidate.group:
        raise ValueError("emitted proposal supplier column/group mismatch")
    # Proposal synthesis precedes the dual-state scoring pass, so fold fields
    # are intentionally empty here.  Supply a validation-only dummy fold to
    # reuse the canonical lattice-structure checks without pretending that a
    # real fold score has already been observed.
    root = candidate.to_root_candidate()
    validate_transport_candidate(
        replace(root, fold_linear=(0.0,), fold_lowrank_features=((0.0,),))
    )


def collect_bounded_reached_proposals(
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    endpoints: int = DEFAULT_ENDPOINTS_PER_SIGN,
    per_module_cap: int = 16,
    global_cap: int = 512,
    allowed_suffixes: Sequence[str] = DEFAULT_ALLOWED_SUFFIXES,
    base_candidates: Sequence[PackedTransport] | None = None,
    expected_group_size: int = DEFAULT_GROUP_SIZE,
) -> dict[str, Any]:
    """Collect bounded proposal transports with streaming global selection.

    ``base_candidates`` is optional but recommended when collecting proposals at
    a reached/base state: any local proposal sharing a base code coordinate is
    rejected immediately so the same proposal bank can be replayed consistently
    from anchor and base states.
    """

    if int(endpoints) != endpoints or int(endpoints) <= 0:
        raise ValueError("endpoints must be a positive integer")
    if int(per_module_cap) != per_module_cap or int(per_module_cap) <= 0:
        raise ValueError("per_module_cap must be a positive integer")
    endpoints = int(endpoints)
    per_module_cap = int(per_module_cap)
    heap = _BoundedProposalHeap(global_cap)
    base_coordinates = _base_coordinate_set(base_candidates)
    eligible_modules = [name for name in modules if _module_allowed(name, allowed_suffixes)]
    visited_modules: list[str] = []
    rejects: dict[str, int] = {}
    local_peak = 0
    candidate_generated = 0
    base_coordinate_conflict_rejected = 0
    handles = []
    started = time.perf_counter()

    def add_rejects(local_rejects: Mapping[str, int]) -> None:
        for key, value in local_rejects.items():
            rejects[key] = rejects.get(key, 0) + int(value)

    def hook_for(name: str, module: torch.nn.Module):
        def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            activation_holder = [inputs[0].detach()]
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor):
                nonlocal base_coordinate_conflict_rejected, candidate_generated, local_peak
                activations = activation_holder.pop()
                terms = module_response_terms_from_tensors(activations, gradient.detach())
                local_proposals, local_rejects = build_proposal_candidates_for_module(
                    module_name=name,
                    module=module,
                    terms=terms,
                    activations=activations,
                    endpoints_per_sign=endpoints,
                    max_module_candidates=per_module_cap,
                    expected_group_size=expected_group_size,
                )
                visited_modules.append(name)
                add_rejects(local_rejects)
                local_peak = max(local_peak, len(local_proposals))
                candidate_generated += len(local_proposals)
                kept, base_conflicts = _filter_base_conflicts(local_proposals, base_coordinates)
                base_coordinate_conflict_rejected += base_conflicts
                if base_conflicts:
                    rejects["base_coordinate_conflict"] = rejects.get("base_coordinate_conflict", 0) + base_conflicts
                for proposal in kept:
                    heap.push(proposal)
                return gradient

            output.register_hook(backward)

        return hook

    forward_passes = 0
    backward_passes = 0
    try:
        for name in eligible_modules:
            handles.append(modules[name].register_forward_hook(hook_for(name, modules[name])))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        forward_passes = 1
        loss = causal_shift_mean_nll(logits, ids)
        loss.backward()
        backward_passes = 1
        proposals = heap.sorted_candidates()
        for proposal in proposals:
            _validate_emitted_proposal(proposal, expected_group_size=expected_group_size)
        combined_peak = heap.peak + local_peak
        combined_peak_bound = int(global_cap) + per_module_cap
        if combined_peak > combined_peak_bound:
            raise RuntimeError("streaming proposal workspace exceeded cap bound")
        return {
            "protocol": "streaming_dual_state_transport_synthesis",
            "loss": float(loss.detach().cpu()),
            "proposals": [proposal.to_dict() for proposal in proposals],
            "proposal_ids": [proposal.id for proposal in proposals],
            "rejects": dict(sorted(rejects.items())),
            "forward_passes": forward_passes,
            "backward_passes": backward_passes,
            "eligible_modules": list(eligible_modules),
            "visited_modules": list(visited_modules),
            "candidate_generated": candidate_generated,
            "base_coordinate_conflict_rejected": base_coordinate_conflict_rejected,
            "heap_offered": heap.offered,
            "candidate_examined": heap.offered,
            "heap_peak": heap.peak,
            "local_peak": local_peak,
            "combined_peak": combined_peak,
            "combined_peak_bound": combined_peak_bound,
            "combined_peak_bound_satisfied": combined_peak <= combined_peak_bound,
            "global_cap": int(global_cap),
            "per_module_cap": per_module_cap,
            "base_coordinate_count": len(base_coordinates),
            "timing_seconds": time.perf_counter() - started,
        }
    finally:
        for handle in handles:
            handle.remove()
