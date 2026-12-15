"""Batch-preserving two-fold streaming scaffold for CIRO row roots.

The collector in this file is deliberately loader-free and audit-free.  Callers
provide a model, a mapping of modules to hook, and exact ``[2, seqlen]`` input
ids.  Each module is processed inside its backward hook in row chunks; no
full-model dense term bank is stored.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any

import torch

from research_propagation.certified_implicit_root_oracle import RootPair, global_top_b_row_roots
from research_propagation.collect_ciro_full_root_rmq import batched_w3_g128_row_chunk_oracle_rmq
from research_propagation.select_activation_quotient_code_transport import unpack_module_quant_state


PROTOCOL = "ciro_twofold_streaming_scaffold_v1"


def per_lane_causal_mean_nll(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Return per batch-lane causal token mean NLL for exact two-fold inputs."""

    if logits.ndim != 3 or ids.ndim != 2:
        raise ValueError("logits must be [2,T,V] and ids must be [2,T]")
    if logits.shape[0] != 2 or ids.shape[0] != 2 or logits.shape[1] != ids.shape[1]:
        raise ValueError("logits/ids must share exact [2,T] batch and sequence dimensions")
    if logits.shape[1] < 2:
        raise ValueError("sequence length must be at least two")
    targets = ids[:, 1:].to(logits.device).long()
    log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    losses = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return losses.mean(dim=1)


def _ensure_twofold_inputs(input_ids: torch.Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] != 2:
        raise ValueError("input_ids must have exact shape [2, seqlen]")
    if input_ids.shape[1] < 2:
        raise ValueError("input_ids seqlen must be at least two")
    if input_ids.dtype not in (torch.int32, torch.int64, torch.long):
        raise ValueError("input_ids must be integer typed")


def _sum_stats(stats_rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    keys = {
        "logical_bucket_sorts",
        "materialized_pairs",
        "queries",
        "row_roots",
        "tensor_sort_calls",
        "visited_endpoints",
        "visited_row_groups",
    }
    return {key: sum(int(row.get(key, 0)) for row in stats_rows) for key in sorted(keys)}


def collect_ciro_twofold_streaming_roots(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    budget: int,
    row_chunk: int = 64,
    oracle: Callable[..., Mapping[str, Any]] = batched_w3_g128_row_chunk_oracle_rmq,
    quant_state_loader: Callable[..., Mapping[str, torch.Tensor]] = unpack_module_quant_state,
    reject_cross_row_conflicts: bool = True,
) -> dict[str, Any]:
    """Collect all per-row CIRO roots with one batch=2 forward/backward."""

    started = time.perf_counter()
    _ensure_twofold_inputs(input_ids)
    if int(row_chunk) != row_chunk or int(row_chunk) <= 0:
        raise ValueError("row_chunk must be a positive integer")
    if not modules:
        raise ValueError("modules must be nonempty")
    row_chunk = int(row_chunk)
    roots: list[RootPair] = []
    module_stats: dict[str, dict[str, Any]] = {}
    stats_rows: list[Mapping[str, Any]] = []
    visited_modules: list[str] = []
    max_chunk_shape = [0, 0, 0]
    handles = []
    activation_holders: list[list[torch.Tensor]] = []
    hooks_removed = False
    forward_passes = 0
    backward_passes = 0
    try:
        for name, module in modules.items():

            def hook_for(module_name: str, hooked_module: torch.nn.Module):
                def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                    holder = [inputs[0].detach()]
                    activation_holders.append(holder)
                    if not output.requires_grad:
                        output.requires_grad_(True)

                    def backward(gradient: torch.Tensor):
                        nonlocal max_chunk_shape
                        activations = holder.pop()
                        if activations.shape[0] != 2 or gradient.shape[0] != 2:
                            raise ValueError("module activation/gradient batch lane must remain size 2")
                        state = quant_state_loader(hooked_module)
                        codes = state["codes"]
                        zeros = state["zeros"]
                        scales = state["scales"]
                        out_features = int(codes.shape[0])
                        in_features = int(codes.shape[1])
                        if activations.shape[-1] != in_features or gradient.shape[-1] != out_features:
                            raise ValueError(f"activation/gradient feature mismatch for {module_name}")
                        local_roots: list[RootPair] = []
                        local_stats = []
                        for row_start in range(0, out_features, row_chunk):
                            row_stop = min(row_start + row_chunk, out_features)
                            grad_chunk = gradient[..., row_start:row_stop].detach()
                            terms = torch.einsum("bto,bti->boi", grad_chunk.float(), activations.float())
                            max_chunk_shape = [
                                max(max_chunk_shape[0], int(terms.shape[0])),
                                max(max_chunk_shape[1], int(terms.shape[1])),
                                max(max_chunk_shape[2], int(terms.shape[2])),
                            ]
                            result = oracle(
                                module_name=module_name,
                                row_start=row_start,
                                codes=codes[row_start:row_stop],
                                scales=scales[row_start:row_stop],
                                zeros=zeros[row_start:row_stop],
                                fold_terms=terms,
                                strict_safe=True,
                            )
                            local_roots.extend(result["row_roots"])
                            local_stats.append(dict(result["stats"]))
                            del terms, grad_chunk, result
                        roots.extend(local_roots)
                        combined = _sum_stats(local_stats)
                        combined["chunks"] = len(local_stats)
                        combined["rows"] = out_features
                        module_stats[module_name] = combined
                        stats_rows.extend(local_stats)
                        visited_modules.append(module_name)
                        return gradient

                    output.register_hook(backward)

                return hook

            handles.append(module.register_forward_hook(hook_for(name, module)))
        model.eval()
        for parameter in model.parameters():
            if parameter.requires_grad:
                raise ValueError("model parameters must be frozen before CIRO streaming collection")
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        forward_passes = 1
        per_fold_nll = per_lane_causal_mean_nll(logits, ids)
        objective = per_fold_nll.sum()
        objective.backward()
        backward_passes = 1
    finally:
        for handle in handles:
            handle.remove()
        hooks_removed = True
        for holder in activation_holders:
            holder.clear()
    visit_counts = Counter(visited_modules)
    missing_modules = sorted(set(modules) - set(visit_counts))
    duplicate_modules = sorted(name for name, count in visit_counts.items() if count != 1)
    if missing_modules or duplicate_modules:
        raise ValueError(
            "each requested module must be visited exactly once; "
            f"missing={missing_modules}, duplicate={duplicate_modules}"
        )
    combined_stats = _sum_stats(stats_rows)
    if int(combined_stats.get("materialized_pairs", 0)) != 0:
        raise ValueError("streaming collector requires materialized_pairs == 0")
    if len(roots) < int(budget):
        raise ValueError("not enough safe row roots to fill exact budget")
    selection = global_top_b_row_roots(roots, budget=int(budget), reject_cross_row_conflicts=reject_cross_row_conflicts)
    receipt = {
        "protocol": PROTOCOL,
        "per_fold_nll": [float(value) for value in per_fold_nll.detach().cpu().tolist()],
        "objective": float(objective.detach().cpu()),
        "forward_passes": forward_passes,
        "backward_passes": backward_passes,
        "visited_modules": visited_modules,
        "visited_module_count": len(visited_modules),
        "module_stats": module_stats,
        "combined_stats": combined_stats,
        "materialized_pairs0": int(combined_stats.get("materialized_pairs", 0)) == 0,
        "dense_full_model_terms_stored": False,
        "max_chunk_shape": max_chunk_shape,
        "hooks_removed": hooks_removed,
        "batch_lanes_preserved": True,
        "timing_seconds": time.perf_counter() - started,
    }
    return {
        "protocol": PROTOCOL,
        "row_roots": roots,
        "selected": selection["selected"],
        "selected_ids": selection["selected_ids"],
        "certificate": selection["certificate"],
        "selection_receipt": selection["receipt"],
        "receipt": receipt,
    }
