"""Batched CIRO row-chunk oracle core.

This file is intentionally limited to the pure tensor first stage of a future
streaming collector.  It does not register model hooks, load inputs, touch audit
data, or require CUDA.  Callers provide one module row chunk plus already
collected two-fold terms, and the code returns at most one exact root-lattice
transport per row.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping

import torch

from research_propagation.certified_implicit_root_oracle import (
    PROTOCOL as CIRO_PROTOCOL,
    RootPair,
    _stable_pair_id,
    global_top_b_row_roots,
)


PROTOCOL = "ciro_full_root_batched_oracle_v1"
GROUP_SIZE = 128


@dataclass(frozen=True)
class BatchedOracleConfig:
    group_size: int = GROUP_SIZE
    strict_safe: bool = True


def _require_tensor_shapes(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    group_size: int,
) -> tuple[int, int, int]:
    if int(group_size) != group_size or int(group_size) <= 0:
        raise ValueError("group_size must be a positive integer")
    group_size = int(group_size)
    if codes.ndim != 2:
        raise ValueError("codes must be shaped [rows, in_features]")
    rows, in_features = int(codes.shape[0]), int(codes.shape[1])
    if rows <= 0 or in_features <= 0 or in_features % group_size != 0:
        raise ValueError("codes must contain positive rows and a multiple of group_size columns")
    groups = in_features // group_size
    if tuple(scales.shape) != (rows, groups):
        raise ValueError("scales must be shaped [rows, groups]")
    if tuple(zeros.shape) != (rows, groups):
        raise ValueError("zeros must be shaped [rows, groups]")
    if tuple(fold_terms.shape) != (2, rows, in_features):
        raise ValueError("fold_terms must be shaped [2, rows, in_features]")
    if codes.dtype not in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.long,
    ):
        raise ValueError("codes must use an integer dtype")
    if int(codes.min().item()) < 0 or int(codes.max().item()) > 7:
        raise ValueError("codes must be W3 integers in [0, 7]")
    return rows, groups, group_size


def _bf16_deltas_by_code(
    *,
    scales: torch.Tensor,
    zeros: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return native-dtype W3 +1/-1 deltas for code buckets.

    ``plus[..., c]`` is the actual BF16 delta for code ``c`` moved to ``c+1``
    for c=0..6.  ``minus[..., c]`` is the delta for code ``c`` moved to
    ``c-1`` for c=1..7.  Invalid edge buckets are filled with NaN.
    """

    if not scales.is_floating_point():
        scales = scales.float()
    zeros_native = zeros.to(dtype=scales.dtype)
    code_values = torch.arange(8, device=scales.device, dtype=scales.dtype)
    values = (scales.unsqueeze(-1) * (code_values - zeros_native.unsqueeze(-1))).to(torch.bfloat16).float()
    nan = torch.full_like(values[..., :1], float("nan"))
    plus = torch.cat([values[..., 1:] - values[..., :-1], nan], dim=-1)
    minus = torch.cat([nan, values[..., :-1] - values[..., 1:]], dim=-1)
    return plus, minus


def _lex_less(
    *,
    robust: torch.Tensor,
    mean: torch.Tensor,
    delta_sign: torch.Tensor,
    delta_low_bits: torch.Tensor,
    recv: torch.Tensor,
    supp: torch.Tensor,
    best_robust: torch.Tensor,
    best_mean: torch.Tensor,
    best_delta_sign: torch.Tensor,
    best_delta_low_bits: torch.Tensor,
    best_recv: torch.Tensor,
    best_supp: torch.Tensor,
) -> torch.Tensor:
    return (
        (robust < best_robust)
        | ((robust == best_robust) & (mean < best_mean))
        | ((robust == best_robust) & (mean == best_mean) & (delta_sign < best_delta_sign))
        | (
            (robust == best_robust)
            & (mean == best_mean)
            & (delta_sign == best_delta_sign)
            & (delta_low_bits < best_delta_low_bits)
        )
        | (
            (robust == best_robust)
            & (mean == best_mean)
            & (delta_sign == best_delta_sign)
            & (delta_low_bits == best_delta_low_bits)
            & (recv < best_recv)
        )
        | (
            (robust == best_robust)
            & (mean == best_mean)
            & (delta_sign == best_delta_sign)
            & (delta_low_bits == best_delta_low_bits)
            & (recv == best_recv)
            & (supp < best_supp)
        )
    )


def _delta_lex_parts(delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return numeric parts matching ``_delta_bits(delta)`` hex lex order."""

    bits = delta.double().view(torch.int64)
    sign = (bits < 0).long()
    low = torch.bitwise_and(bits, 0x7FFFFFFFFFFFFFFF)
    return sign, low


def _prefix_top2(
    *,
    primary_sorted: torch.Tensor,
    secondary_sorted: torch.Tensor,
    local_sorted: torch.Tensor,
    valid_sorted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = primary_sorted.shape[:-1]
    inf = torch.full(shape, float("inf"), device=primary_sorted.device)
    missing = torch.full(shape, -1, dtype=torch.long, device=primary_sorted.device)
    best1_primary = inf.clone()
    best1_secondary = inf.clone()
    best1_local = missing.clone()
    best2_primary = inf.clone()
    best2_secondary = inf.clone()
    best2_local = missing.clone()
    out1: list[torch.Tensor] = []
    out2: list[torch.Tensor] = []
    for pos in range(primary_sorted.shape[-1]):
        primary = primary_sorted[..., pos]
        secondary = secondary_sorted[..., pos]
        local = local_sorted[..., pos]
        valid = valid_sorted[..., pos]
        better1 = valid & (
            (primary < best1_primary)
            | ((primary == best1_primary) & (secondary < best1_secondary))
            | ((primary == best1_primary) & (secondary == best1_secondary) & (local < best1_local))
        )
        old1_primary = best1_primary
        old1_secondary = best1_secondary
        old1_local = best1_local
        better2 = valid & ~better1 & (
            (primary < best2_primary)
            | ((primary == best2_primary) & (secondary < best2_secondary))
            | ((primary == best2_primary) & (secondary == best2_secondary) & (local < best2_local))
        )
        best2_primary = torch.where(better1, old1_primary, torch.where(better2, primary, best2_primary))
        best2_secondary = torch.where(better1, old1_secondary, torch.where(better2, secondary, best2_secondary))
        best2_local = torch.where(better1, old1_local, torch.where(better2, local, best2_local))
        best1_primary = torch.where(better1, primary, best1_primary)
        best1_secondary = torch.where(better1, secondary, best1_secondary)
        best1_local = torch.where(better1, local, best1_local)
        out1.append(best1_local.clone())
        out2.append(best2_local.clone())
    return torch.stack(out1, dim=-1), torch.stack(out2, dim=-1)


def _suffix_top2(
    *,
    primary_sorted: torch.Tensor,
    secondary_sorted: torch.Tensor,
    local_sorted: torch.Tensor,
    valid_sorted: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    rev1, rev2 = _prefix_top2(
        primary_sorted=primary_sorted.flip(-1),
        secondary_sorted=secondary_sorted.flip(-1),
        local_sorted=local_sorted.flip(-1),
        valid_sorted=valid_sorted.flip(-1),
    )
    return rev1.flip(-1), rev2.flip(-1)


def _gather_by_local(values: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
    safe = local.clamp_min(0)
    if safe.ndim == values.ndim:
        gathered = values.gather(-1, safe)
    else:
        gathered = values.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return torch.where(local >= 0, gathered, torch.full_like(gathered, float("nan")))


def _gather_ranked_locals(ranked_locals: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    safe_index = index.clamp(0, ranked_locals.shape[-1] - 1)
    if safe_index.ndim == ranked_locals.ndim:
        return ranked_locals.gather(-1, safe_index)
    return ranked_locals.gather(-1, safe_index.unsqueeze(-1)).squeeze(-1)


def _candidate_metrics_from_suppliers(
    *,
    receiver_local: torch.Tensor,
    supplier_local: torch.Tensor,
    delta: torch.Tensor,
    term0: torch.Tensor,
    term1: torch.Tensor,
    strict_safe: bool,
) -> dict[str, torch.Tensor]:
    d = delta.unsqueeze(-1)
    valid = (supplier_local >= 0) & (supplier_local != receiver_local) & torch.isfinite(d)
    recv_t0 = _gather_by_local(term0, receiver_local)
    recv_t1 = _gather_by_local(term1, receiver_local)
    supp_t0 = _gather_by_local(term0, supplier_local)
    supp_t1 = _gather_by_local(term1, supplier_local)
    fold0 = d * recv_t0 - d * supp_t0
    fold1 = d * recv_t1 - d * supp_t1
    robust = torch.maximum(fold0, fold1)
    mean = (fold0 + fold1) / 2.0
    delta_sign, delta_low_bits = _delta_lex_parts(delta)
    delta_sign = delta_sign.unsqueeze(-1).expand_as(supplier_local)
    delta_low_bits = delta_low_bits.unsqueeze(-1).expand_as(supplier_local)
    valid = valid & torch.isfinite(fold0) & torch.isfinite(fold1)
    if strict_safe:
        valid = valid & (fold0 < 0.0) & (fold1 < 0.0)
    return {
        "valid": valid,
        "robust": robust,
        "mean": mean,
        "receiver": receiver_local,
        "supplier": supplier_local,
        "delta_sign": delta_sign,
        "delta_low_bits": delta_low_bits,
        "fold0": fold0,
        "fold1": fold1,
        "delta": d.expand_as(supplier_local),
    }


def _axis_min(values: torch.Tensor, mask: torch.Tensor, *, fill: int | float) -> torch.Tensor:
    fill_tensor = torch.full_like(values, fill)
    return torch.where(mask, values, fill_tensor).min(dim=-1).values


def _reduce_candidate_axis(metrics: Mapping[str, torch.Tensor], *, group_size: int) -> dict[str, torch.Tensor]:
    valid = metrics["valid"]
    robust = metrics["robust"]
    mean = metrics["mean"]
    delta_sign = metrics["delta_sign"]
    delta_low_bits = metrics["delta_low_bits"]
    receiver = metrics["receiver"]
    supplier = metrics["supplier"]
    inf = float("inf")
    max_i64 = 0x7FFFFFFFFFFFFFFF
    best_robust = _axis_min(robust, valid, fill=inf)
    mask = valid & (robust == best_robust.unsqueeze(-1))
    best_mean = _axis_min(mean, mask, fill=inf)
    mask = mask & (mean == best_mean.unsqueeze(-1))
    best_delta_sign = _axis_min(delta_sign, mask, fill=2)
    mask = mask & (delta_sign == best_delta_sign.unsqueeze(-1))
    best_delta_low_bits = _axis_min(delta_low_bits, mask, fill=max_i64)
    mask = mask & (delta_low_bits == best_delta_low_bits.unsqueeze(-1))
    best_receiver = _axis_min(receiver, mask, fill=group_size)
    mask = mask & (receiver == best_receiver.unsqueeze(-1))
    best_supplier = _axis_min(supplier, mask, fill=group_size)
    mask = mask & (supplier == best_supplier.unsqueeze(-1))
    best_fold0 = _axis_min(metrics["fold0"], mask, fill=inf)
    best_fold1 = _axis_min(metrics["fold1"], mask, fill=inf)
    best_delta = _axis_min(metrics["delta"], mask, fill=inf)
    any_valid = valid.any(dim=-1)
    best_fold0 = torch.where(any_valid, best_fold0, torch.zeros_like(best_fold0))
    best_fold1 = torch.where(any_valid, best_fold1, torch.zeros_like(best_fold1))
    best_delta = torch.where(any_valid, best_delta, torch.zeros_like(best_delta))
    return {
        "valid": any_valid,
        "robust": best_robust,
        "mean": best_mean,
        "receiver": best_receiver,
        "supplier": best_supplier,
        "delta_sign": best_delta_sign,
        "delta_low_bits": best_delta_low_bits,
        "fold0": best_fold0,
        "fold1": best_fold1,
        "delta": best_delta,
    }


def batched_w3_g128_row_chunk_oracle(
    *,
    module_name: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    group_size: int = GROUP_SIZE,
    strict_safe: bool = True,
) -> dict[str, Any]:
    """Compute one exact CIRO root per row using tensorized W3/G128 buckets.

    The implementation loops over the seven W3 receiver code buckets and the
    128 coordinates in a group, but never loops over row/group pairs or
    materializes receiver/supplier pair matrices.
    """

    started = time.perf_counter()
    rows, groups, group_size = _require_tensor_shapes(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        group_size=group_size,
    )
    device = fold_terms.device
    codes = codes.to(device=device, dtype=torch.long)
    scales = scales.to(device=device)
    zeros = zeros.to(device=device)
    terms = fold_terms.to(device=device).float()
    codes_g = codes.reshape(rows, groups, group_size)
    term0 = terms[0].reshape(rows, groups, group_size)
    term1 = terms[1].reshape(rows, groups, group_size)
    finite_terms = torch.isfinite(term0) & torch.isfinite(term1)
    plus_delta_by_code, minus_delta_by_code = _bf16_deltas_by_code(scales=scales, zeros=zeros)
    minus_delta = minus_delta_by_code.gather(-1, codes_g.clamp(0, 7))
    finite_minus = torch.isfinite(minus_delta)

    shape = (rows, groups)
    inf = torch.full(shape, float("inf"), device=device)
    best_robust = inf.clone()
    best_mean = inf.clone()
    best_recv = torch.full(shape, group_size, dtype=torch.long, device=device)
    best_supp = torch.full(shape, group_size, dtype=torch.long, device=device)
    best_delta_sign = torch.full(shape, 2, dtype=torch.long, device=device)
    best_delta_low_bits = torch.full(shape, 0x7FFFFFFFFFFFFFFF, dtype=torch.long, device=device)
    best_fold0 = torch.zeros(shape, dtype=torch.float32, device=device)
    best_fold1 = torch.zeros(shape, dtype=torch.float32, device=device)
    best_delta = torch.zeros(shape, dtype=torch.float32, device=device)

    local = torch.arange(group_size, device=device, dtype=torch.long).view(1, 1, group_size).expand(rows, groups, group_size)
    logical_bucket_sorts = torch.zeros((), dtype=torch.long, device=device)
    queries = torch.zeros((), dtype=torch.long, device=device)
    tensor_sort_calls = 0
    for receiver_code in range(7):
        delta = plus_delta_by_code[..., receiver_code]
        receiver_bucket_exists = (codes_g == receiver_code) & finite_terms
        valid_delta = torch.isfinite(delta) & (delta != 0.0)
        supplier_valid = (codes_g > 0) & finite_terms & finite_minus & valid_delta.unsqueeze(-1) & (minus_delta == -delta.unsqueeze(-1))
        supplier_bucket_exists = supplier_valid.any(dim=-1)
        receiver_bucket_rg = (receiver_bucket_exists & valid_delta.unsqueeze(-1)).any(dim=-1)
        logical_bucket_sorts += (receiver_bucket_rg & supplier_bucket_exists).sum()
        receiver_query_valid = receiver_bucket_exists & valid_delta.unsqueeze(-1) & supplier_bucket_exists.unsqueeze(-1)
        queries += receiver_query_valid.sum()
        tensor_sort_calls += 1
        b0 = -delta.unsqueeze(-1) * term0
        b1 = -delta.unsqueeze(-1) * term1
        z = b0 - b1
        z_masked = torch.where(supplier_valid, z, torch.full_like(z, float("inf")))
        z_sorted, order = torch.sort(z_masked, dim=-1, stable=True)
        local_sorted = local.gather(-1, order)
        b0_sorted = b0.gather(-1, order)
        b1_sorted = b1.gather(-1, order)
        supplier_sorted_valid = torch.isfinite(z_sorted)
        prefix_first, prefix_second = _prefix_top2(
            primary_sorted=b1_sorted,
            secondary_sorted=b0_sorted + b1_sorted,
            local_sorted=local_sorted,
            valid_sorted=supplier_sorted_valid,
        )
        suffix_first, suffix_second = _suffix_top2(
            primary_sorted=b0_sorted,
            secondary_sorted=b0_sorted + b1_sorted,
            local_sorted=local_sorted,
            valid_sorted=supplier_sorted_valid,
        )

        x = delta.unsqueeze(-1) * term0 - delta.unsqueeze(-1) * term1
        split = torch.searchsorted(z_sorted.contiguous(), (-x).contiguous(), right=True)
        receiver_local = local
        prefix_index = split - 1
        prefix_first_local = _gather_ranked_locals(prefix_first, prefix_index)
        prefix_second_local = _gather_ranked_locals(prefix_second, prefix_index)
        prefix_local = torch.where(prefix_first_local == receiver_local, prefix_second_local, prefix_first_local)
        prefix_local = torch.where((split > 0) & receiver_query_valid, prefix_local, torch.full_like(prefix_local, -1))
        suffix_index = split
        suffix_first_local = _gather_ranked_locals(suffix_first, suffix_index)
        suffix_second_local = _gather_ranked_locals(suffix_second, suffix_index)
        suffix_local = torch.where(suffix_first_local == receiver_local, suffix_second_local, suffix_first_local)
        suffix_local = torch.where((split < group_size) & receiver_query_valid, suffix_local, torch.full_like(suffix_local, -1))
        candidate_metrics = _candidate_metrics_from_suppliers(
            receiver_local=torch.cat([receiver_local, receiver_local], dim=-1),
            supplier_local=torch.cat([prefix_local, suffix_local], dim=-1),
            delta=delta,
            term0=term0,
            term1=term1,
            strict_safe=strict_safe,
        )
        code_best = _reduce_candidate_axis(candidate_metrics, group_size=group_size)
        better = code_best["valid"] & _lex_less(
            robust=code_best["robust"],
            mean=code_best["mean"],
            delta_sign=code_best["delta_sign"],
            delta_low_bits=code_best["delta_low_bits"],
            recv=code_best["receiver"],
            supp=code_best["supplier"],
            best_robust=best_robust,
            best_mean=best_mean,
            best_delta_sign=best_delta_sign,
            best_delta_low_bits=best_delta_low_bits,
            best_recv=best_recv,
            best_supp=best_supp,
        )
        best_robust = torch.where(better, code_best["robust"], best_robust)
        best_mean = torch.where(better, code_best["mean"], best_mean)
        best_recv = torch.where(better, code_best["receiver"], best_recv)
        best_supp = torch.where(better, code_best["supplier"], best_supp)
        best_delta_sign = torch.where(better, code_best["delta_sign"], best_delta_sign)
        best_delta_low_bits = torch.where(better, code_best["delta_low_bits"], best_delta_low_bits)
        best_fold0 = torch.where(better, code_best["fold0"], best_fold0)
        best_fold1 = torch.where(better, code_best["fold1"], best_fold1)
        best_delta = torch.where(better, code_best["delta"], best_delta)

    row_best_robust = torch.full((rows,), float("inf"), device=device)
    row_best_mean = torch.full((rows,), float("inf"), device=device)
    row_best_group = torch.full((rows,), groups, dtype=torch.long, device=device)
    row_best_recv = torch.full((rows,), group_size, dtype=torch.long, device=device)
    row_best_supp = torch.full((rows,), group_size, dtype=torch.long, device=device)
    row_best_delta_sign = torch.full((rows,), 2, dtype=torch.long, device=device)
    row_best_delta_low_bits = torch.full((rows,), 0x7FFFFFFFFFFFFFFF, dtype=torch.long, device=device)
    row_best_fold0 = torch.zeros((rows,), dtype=torch.float32, device=device)
    row_best_fold1 = torch.zeros((rows,), dtype=torch.float32, device=device)
    row_best_delta = torch.zeros((rows,), dtype=torch.float32, device=device)
    for group in range(groups):
        group_tensor = torch.full((rows,), group, dtype=torch.long, device=device)
        robust = best_robust[:, group]
        mean = best_mean[:, group]
        better = (
            (robust < row_best_robust)
            | ((robust == row_best_robust) & (mean < row_best_mean))
            | ((robust == row_best_robust) & (mean == row_best_mean) & (group_tensor < row_best_group))
            | (
                (robust == row_best_robust)
                & (mean == row_best_mean)
                & (group_tensor == row_best_group)
                & (best_delta_sign[:, group] < row_best_delta_sign)
            )
            | (
                (robust == row_best_robust)
                & (mean == row_best_mean)
                & (group_tensor == row_best_group)
                & (best_delta_sign[:, group] == row_best_delta_sign)
                & (best_delta_low_bits[:, group] < row_best_delta_low_bits)
            )
            | (
                (robust == row_best_robust)
                & (mean == row_best_mean)
                & (group_tensor == row_best_group)
                & (best_delta_sign[:, group] == row_best_delta_sign)
                & (best_delta_low_bits[:, group] == row_best_delta_low_bits)
                & (best_recv[:, group] < row_best_recv)
            )
            | (
                (robust == row_best_robust)
                & (mean == row_best_mean)
                & (group_tensor == row_best_group)
                & (best_delta_sign[:, group] == row_best_delta_sign)
                & (best_delta_low_bits[:, group] == row_best_delta_low_bits)
                & (best_recv[:, group] == row_best_recv)
                & (best_supp[:, group] < row_best_supp)
            )
        )
        row_best_robust = torch.where(better, robust, row_best_robust)
        row_best_mean = torch.where(better, mean, row_best_mean)
        row_best_group = torch.where(better, group_tensor, row_best_group)
        row_best_recv = torch.where(better, best_recv[:, group], row_best_recv)
        row_best_supp = torch.where(better, best_supp[:, group], row_best_supp)
        row_best_delta_sign = torch.where(better, best_delta_sign[:, group], row_best_delta_sign)
        row_best_delta_low_bits = torch.where(better, best_delta_low_bits[:, group], row_best_delta_low_bits)
        row_best_fold0 = torch.where(better, best_fold0[:, group], row_best_fold0)
        row_best_fold1 = torch.where(better, best_fold1[:, group], row_best_fold1)
        row_best_delta = torch.where(better, best_delta[:, group], row_best_delta)

    roots: list[RootPair] = []
    for local_row in torch.nonzero(torch.isfinite(row_best_robust.detach().cpu()), as_tuple=False).flatten().tolist():
        row = int(row_start) + int(local_row)
        group = int(row_best_group[local_row].detach().cpu())
        recv_local = int(row_best_recv[local_row].detach().cpu())
        supp_local = int(row_best_supp[local_row].detach().cpu())
        receiver_col = group * group_size + recv_local
        supplier_col = group * group_size + supp_local
        delta = float(row_best_delta[local_row].detach().cpu())
        fold0 = float(row_best_fold0[local_row].detach().cpu())
        fold1 = float(row_best_fold1[local_row].detach().cpu())
        stable_id = _stable_pair_id(module_name, row, group, delta, receiver_col, supplier_col)
        legacy_id = f"{module_name}|r{row:05d}|g{group:04d}|recv{receiver_col:06d}|send{supplier_col:06d}"
        roots.append(
            RootPair(
                id=legacy_id,
                module=module_name,
                row=row,
                group=group,
                receiver_col=receiver_col,
                supplier_col=supplier_col,
                delta=delta,
                fold_linear=(fold0, fold1),
                robust_cost=max(fold0, fold1),
                mean_cost=(fold0 + fold1) / 2.0,
                stable_pair_id=stable_id,
            )
        )
    stats = {
        "protocol": PROTOCOL,
        "ciro_core_protocol": CIRO_PROTOCOL,
        "rows": rows,
        "groups": groups,
        "group_size": group_size,
        "row_roots": len(roots),
        "visited_row_groups": rows * groups,
        "visited_endpoints": rows * groups * group_size * 2,
        "logical_bucket_sorts": int(logical_bucket_sorts.item()),
        "tensor_sort_calls": tensor_sort_calls,
        "queries": int(queries.item()),
        "materialized_pairs": 0,
        "strict_safe": strict_safe,
        "timing_seconds": time.perf_counter() - started,
    }
    return {"protocol": PROTOCOL, "row_roots": roots, "stats": stats}


def select_global_top_b(
    row_roots: list[RootPair],
    *,
    budget: int,
    reject_cross_row_conflicts: bool = True,
) -> dict[str, Any]:
    """Small wrapper that keeps the streaming core tied to the CIRO certificate."""

    return global_top_b_row_roots(row_roots, budget=budget, reject_cross_row_conflicts=reject_cross_row_conflicts)


def normalize_oracle_result(result: Mapping[str, Any]) -> dict[str, Any]:
    if result.get("protocol") != PROTOCOL:
        raise ValueError("unexpected oracle protocol")
    roots = result.get("row_roots")
    stats = result.get("stats")
    if not isinstance(roots, list) or not all(isinstance(root, RootPair) for root in roots):
        raise ValueError("row_roots must be a list of RootPair")
    if not isinstance(stats, Mapping) or int(stats.get("materialized_pairs", -1)) != 0:
        raise ValueError("oracle stats must certify materialized_pairs=0")
    return {"row_roots": roots, "stats": dict(stats)}
