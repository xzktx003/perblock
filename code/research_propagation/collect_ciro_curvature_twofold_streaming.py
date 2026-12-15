"""Batch-preserving two-fold streaming scaffold for curvature-damped CIRO.

This scaffold mirrors the canonical CIRO two-fold collector while adding a
local curvature majorizer.  It is intentionally loader-free, audit-free, and
GPU-runner-free: callers provide an already-loaded frozen model, exact
``[2, seqlen]`` construction inputs, and the quantized modules to hook.

Per module, the backward hook immediately reduces activations/gradients into
row chunks and calls the supplied row oracle.  Fold energies are computed once
per module as ``sum_t activation[b,t,i]^2`` with shape ``[2,in]``.  Each row
chunk passes a stride-0 expanded view ``[2,R,in]`` to the curvature oracle, so
the collector does not persist a per-row dense energy copy or a full-model term
bank.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import math
import time
from typing import Any

import torch

from research_propagation.collect_ciro_curvature_rmq import batched_curvature_w3_g128_row_chunk_oracle_rmq
from research_propagation.collect_ciro_twofold_streaming import per_lane_causal_mean_nll
from research_propagation.select_activation_quotient_code_transport import unpack_module_quant_state
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


PROTOCOL = "ciro_curvature_twofold_streaming_scaffold_v2"


def _ensure_twofold_inputs(input_ids: torch.Tensor) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] != 2:
        raise ValueError("input_ids must have exact shape [2, seqlen]")
    if input_ids.shape[1] < 2:
        raise ValueError("input_ids seqlen must be at least two")
    if input_ids.dtype not in (torch.int32, torch.int64, torch.long):
        raise ValueError("input_ids must be integer typed")


def _validate_betas(betas: tuple[float, float]) -> tuple[float, float]:
    if len(betas) != 2:
        raise ValueError("betas must contain exactly two folds")
    parsed = (float(betas[0]), float(betas[1]))
    if any((not math.isfinite(beta)) or beta < 0.0 for beta in parsed):
        raise ValueError("betas must be finite nonnegative")
    return parsed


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


def _selection_certificate_summary(selection_receipt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "selected_U_majorized": float(selection_receipt["selected_U_majorized"]),
        "selected_majorized_fold_sums": list(selection_receipt["selected_majorized_fold_sums"]),
        "selected_linear_fold_sums": list(selection_receipt["selected_linear_fold_sums"]),
        "selected_quadratic_energy_fold_sums": list(
            selection_receipt["selected_quadratic_energy_fold_sums"]
        ),
        "selected_penalty_fold_sums": list(selection_receipt["selected_penalty_fold_sums"]),
        "local_curvature_surrogate_only": bool(selection_receipt["local_curvature_surrogate_only"]),
        "transformer_nll_certificate": bool(selection_receipt["transformer_nll_certificate"]),
    }


def collect_ciro_curvature_twofold_streaming_roots(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    budget: int,
    betas: tuple[float, float],
    row_chunk: int = 64,
    oracle: Callable[..., Mapping[str, Any]] = batched_curvature_w3_g128_row_chunk_oracle_rmq,
    quant_state_loader: Callable[..., Mapping[str, torch.Tensor]] = unpack_module_quant_state,
    reject_cross_row_conflicts: bool = True,
) -> dict[str, Any]:
    """Collect curvature-damped row roots with one exact batch=2 F/B pass."""

    started = time.perf_counter()
    _ensure_twofold_inputs(input_ids)
    betas = _validate_betas(betas)
    if int(row_chunk) != row_chunk or int(row_chunk) <= 0:
        raise ValueError("row_chunk must be a positive integer")
    if not modules:
        raise ValueError("modules must be nonempty")
    if reject_cross_row_conflicts is not True:
        raise ValueError("streaming exact selector requires reject_cross_row_conflicts=True")
    physical_module_names: dict[int, str] = {}
    for module_name, module in modules.items():
        physical_id = id(module)
        if physical_id in physical_module_names:
            raise ValueError(
                "each physical module must appear under exactly one name; "
                f"duplicate aliases={[physical_module_names[physical_id], module_name]}"
            )
        physical_module_names[physical_id] = str(module_name)
    row_chunk = int(row_chunk)

    selector = StreamingCurvatureTopB(budget=int(budget))
    module_stats: dict[str, dict[str, Any]] = {}
    stats_rows: list[Mapping[str, Any]] = []
    visited_modules: list[str] = []
    backward_visit_counts: Counter[str] = Counter()
    max_term_shape = [0, 0, 0]
    max_energy_shape = [0, 0]
    max_oracle_energy_shape = [0, 0, 0]
    energy_expand_stride0 = True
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
                        nonlocal energy_expand_stride0, max_energy_shape, max_oracle_energy_shape, max_term_shape
                        backward_visit_counts[module_name] += 1
                        if backward_visit_counts[module_name] != 1:
                            raise ValueError(
                                "each requested module must be visited exactly once; "
                                f"missing=[], duplicate={[module_name]}"
                            )
                        visited_modules.append(module_name)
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
                        fold_energy = activations.float().square().sum(dim=1)
                        max_energy_shape = [
                            max(max_energy_shape[0], int(fold_energy.shape[0])),
                            max(max_energy_shape[1], int(fold_energy.shape[1])),
                        ]
                        local_stats = []
                        for row_start in range(0, out_features, row_chunk):
                            row_stop = min(row_start + row_chunk, out_features)
                            grad_chunk = gradient[..., row_start:row_stop].detach()
                            terms = torch.einsum("bto,bti->boi", grad_chunk.float(), activations.float())
                            energy_view = fold_energy.unsqueeze(1).expand(-1, row_stop - row_start, -1)
                            energy_expand_stride0 = energy_expand_stride0 and energy_view.stride()[1] == 0
                            max_term_shape = [
                                max(max_term_shape[0], int(terms.shape[0])),
                                max(max_term_shape[1], int(terms.shape[1])),
                                max(max_term_shape[2], int(terms.shape[2])),
                            ]
                            max_oracle_energy_shape = [
                                max(max_oracle_energy_shape[0], int(energy_view.shape[0])),
                                max(max_oracle_energy_shape[1], int(energy_view.shape[1])),
                                max(max_oracle_energy_shape[2], int(energy_view.shape[2])),
                            ]
                            result = oracle(
                                module_name=module_name,
                                row_start=row_start,
                                codes=codes[row_start:row_stop],
                                scales=scales[row_start:row_stop],
                                zeros=zeros[row_start:row_stop],
                                fold_terms=terms,
                                fold_energies=energy_view,
                                betas=betas,
                                strict_safe=True,
                            )
                            chunk_roots = list(result["row_roots"])
                            selector.add_chunk(
                                module=module_name,
                                row_start=row_start,
                                row_stop=row_stop,
                                roots=chunk_roots,
                            )
                            local_stats.append(dict(result["stats"]))
                            del chunk_roots, energy_view, terms, grad_chunk, result
                        combined = _sum_stats(local_stats)
                        combined["chunks"] = len(local_stats)
                        combined["rows"] = out_features
                        module_stats[module_name] = combined
                        stats_rows.extend(local_stats)
                        return gradient

                    output.register_hook(backward)

                return hook

            handles.append(module.register_forward_hook(hook_for(name, module)))
        model.eval()
        for parameter in model.parameters():
            if parameter.requires_grad:
                raise ValueError("model parameters must be frozen before CIRO curvature streaming collection")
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
    if selector.total_row_roots < int(budget):
        raise ValueError("not enough safe curvature row roots to fill exact budget")
    selection = selector.finalize()
    certificate_summary = _selection_certificate_summary(selection["receipt"])
    receipt = {
        "protocol": PROTOCOL,
        "betas": [float(betas[0]), float(betas[1])],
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
        "full_row_root_list_materialized": False,
        "streaming_total_row_roots": selection["receipt"]["total_row_roots"],
        "streaming_root_records_retained_max": selection["receipt"]["max_retained"],
        "streaming_root_records_bound": selection["receipt"]["retained_bound"],
        "fold_energy_row_expand_view": True,
        "fold_energy_row_expand_stride0": energy_expand_stride0,
        "max_term_shape": max_term_shape,
        "max_energy_shape": max_energy_shape,
        "max_oracle_energy_shape": max_oracle_energy_shape,
        "hooks_removed": hooks_removed,
        "batch_lanes_preserved": True,
        "selection_certificate": certificate_summary,
        "timing_seconds": time.perf_counter() - started,
    }
    return {
        "protocol": PROTOCOL,
        "selected": selection["selected"],
        "selected_ids": selection["selected_ids"],
        "certificate": selection["certificate"],
        "selection_receipt": selection["receipt"],
        "receipt": receipt,
    }
