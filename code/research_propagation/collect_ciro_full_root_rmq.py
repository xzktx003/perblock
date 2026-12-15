"""RMQ-accelerated batched CIRO row-chunk oracle.

This module keeps the public shape of the first-stage batched oracle but
replaces prefix/suffix scans with sparse-table range-min queries over the
supplier z-order.  It is device-agnostic and does not load models or data.
"""

from __future__ import annotations

import time
from typing import Any

import torch

from research_propagation.certified_implicit_root_oracle import RootPair, _stable_pair_id
from research_propagation.collect_ciro_full_root_streaming import (
    GROUP_SIZE,
    PROTOCOL as BATCHED_CIRO_PROTOCOL,
    _bf16_deltas_by_code,
    _candidate_metrics_from_suppliers,
    _lex_less,
    _reduce_candidate_axis,
    _require_tensor_shapes,
)


PROTOCOL = "ciro_full_root_batched_rmq_oracle_v1"
RMQ_LEVELS = 8


def _legacy_transport_id(module: str, row: int, group: int, receiver_col: int, supplier_col: int) -> str:
    return f"{module}|r{row:05d}|g{group:04d}|recv{receiver_col:06d}|send{supplier_col:06d}"


def _lex_rank(primary: torch.Tensor, secondary: torch.Tensor, local: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    n = primary.shape[-1]
    big_float = torch.full_like(primary, float("inf"))
    big_int = torch.full_like(local, n)
    primary_key = torch.where(valid, primary, big_float)
    secondary_key = torch.where(valid, secondary, big_float)
    local_key = torch.where(valid, local, big_int)
    order = torch.argsort(local_key, dim=-1, stable=True)
    secondary_ordered = secondary_key.gather(-1, order)
    order = order.gather(-1, torch.argsort(secondary_ordered, dim=-1, stable=True))
    primary_ordered = primary_key.gather(-1, order)
    order = order.gather(-1, torch.argsort(primary_ordered, dim=-1, stable=True))
    ranks_sorted = torch.arange(n, device=primary.device, dtype=torch.long).view(*([1] * (primary.ndim - 1)), n).expand_as(order)
    ranks = torch.empty_like(order)
    ranks.scatter_(-1, order, ranks_sorted)
    return ranks


def _build_rmq(ranks: torch.Tensor) -> tuple[torch.Tensor, ...]:
    table = [ranks]
    for level in range(1, RMQ_LEVELS):
        span = 1 << (level - 1)
        previous = table[-1]
        right = torch.cat([previous[..., span:], torch.full_like(previous[..., :span], ranks.shape[-1])], dim=-1)
        table.append(torch.minimum(previous, right))
    return tuple(table)


def _rmq_query(table: tuple[torch.Tensor, ...], left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    n = table[0].shape[-1]
    length = (right - left).clamp_min(0)
    safe_left = left.clamp(0, n - 1)
    safe_right = right.clamp(0, n)
    result = torch.full_like(left, n)
    for level in range(RMQ_LEVELS):
        span = 1 << level
        level_mask = (length >= span) & (length < (span << 1))
        right_start = (safe_right - span).clamp(0, n - 1)
        candidate = torch.minimum(
            table[level].gather(-1, safe_left),
            table[level].gather(-1, right_start),
        )
        result = torch.where(level_mask, candidate, result)
    return torch.where(length > 0, result, torch.full_like(result, n))


def _rank_to_local(
    *,
    rank: torch.Tensor,
    rank_to_zpos: torch.Tensor,
    local_sorted: torch.Tensor,
    valid_count: torch.Tensor,
) -> torch.Tensor:
    n = local_sorted.shape[-1]
    valid = rank < valid_count.unsqueeze(-1)
    safe_rank = rank.clamp(0, n - 1)
    zpos = rank_to_zpos.gather(-1, safe_rank)
    local = local_sorted.gather(-1, zpos)
    return torch.where(valid, local, torch.full_like(local, -1))


def _query_excluding_self(
    *,
    table: tuple[torch.Tensor, ...],
    left: torch.Tensor,
    right: torch.Tensor,
    receiver_local: torch.Tensor,
    self_zpos: torch.Tensor,
    self_is_supplier: torch.Tensor,
) -> torch.Tensor:
    self_in_range = self_is_supplier & (self_zpos >= left) & (self_zpos < right)
    direct = _rmq_query(table, left, right)
    left_rank = _rmq_query(table, left, self_zpos)
    right_rank = _rmq_query(table, self_zpos + 1, right)
    split = torch.minimum(left_rank, right_rank)
    rank = torch.where(self_in_range, split, direct)
    return torch.where(receiver_local >= 0, rank, torch.full_like(rank, table[0].shape[-1]))


def batched_w3_g128_row_chunk_oracle_rmq(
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
    """Compute one exact root per row with sparse-table supplier RMQ."""

    started = time.perf_counter()
    rows, groups, group_size = _require_tensor_shapes(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        group_size=group_size,
    )
    if group_size != GROUP_SIZE:
        raise ValueError("RMQ oracle currently requires W3/G128 group_size=128")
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
    z_positions = local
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
        valid_count = supplier_sorted_valid.sum(dim=-1)
        prefix_rank = _lex_rank(b1_sorted, b0_sorted + b1_sorted, local_sorted, supplier_sorted_valid)
        suffix_rank = _lex_rank(b0_sorted, b0_sorted + b1_sorted, local_sorted, supplier_sorted_valid)
        prefix_table = _build_rmq(prefix_rank)
        suffix_table = _build_rmq(suffix_rank)
        prefix_rank_to_zpos = torch.empty_like(prefix_rank)
        suffix_rank_to_zpos = torch.empty_like(suffix_rank)
        prefix_rank_to_zpos.scatter_(-1, prefix_rank, z_positions)
        suffix_rank_to_zpos.scatter_(-1, suffix_rank, z_positions)
        zpos_by_local = torch.empty_like(local_sorted)
        zpos_by_local.scatter_(-1, local_sorted, z_positions)
        self_zpos = zpos_by_local.gather(-1, local)
        self_is_supplier = supplier_valid

        x = delta.unsqueeze(-1) * term0 - delta.unsqueeze(-1) * term1
        split = torch.searchsorted(z_sorted.contiguous(), (-x).contiguous(), right=True)
        left = torch.zeros_like(split)
        right = torch.full_like(split, group_size)
        prefix_rank_selected = _query_excluding_self(
            table=prefix_table,
            left=left,
            right=split,
            receiver_local=local,
            self_zpos=self_zpos,
            self_is_supplier=self_is_supplier,
        )
        suffix_rank_selected = _query_excluding_self(
            table=suffix_table,
            left=split,
            right=right,
            receiver_local=local,
            self_zpos=self_zpos,
            self_is_supplier=self_is_supplier,
        )
        prefix_local = _rank_to_local(
            rank=prefix_rank_selected,
            rank_to_zpos=prefix_rank_to_zpos,
            local_sorted=local_sorted,
            valid_count=valid_count,
        )
        suffix_local = _rank_to_local(
            rank=suffix_rank_selected,
            rank_to_zpos=suffix_rank_to_zpos,
            local_sorted=local_sorted,
            valid_count=valid_count,
        )
        prefix_local = torch.where(receiver_query_valid, prefix_local, torch.full_like(prefix_local, -1))
        suffix_local = torch.where(receiver_query_valid, suffix_local, torch.full_like(suffix_local, -1))
        candidate_metrics = _candidate_metrics_from_suppliers(
            receiver_local=torch.cat([local, local], dim=-1),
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
        roots.append(
            RootPair(
                id=_legacy_transport_id(module_name, row, group, receiver_col, supplier_col),
                module=module_name,
                row=row,
                group=group,
                receiver_col=receiver_col,
                supplier_col=supplier_col,
                delta=delta,
                fold_linear=(fold0, fold1),
                robust_cost=max(fold0, fold1),
                mean_cost=(fold0 + fold1) / 2.0,
                stable_pair_id=_stable_pair_id(module_name, row, group, delta, receiver_col, supplier_col),
            )
        )
    stats = {
        "protocol": PROTOCOL,
        "reference_batched_protocol": BATCHED_CIRO_PROTOCOL,
        "rows": rows,
        "groups": groups,
        "group_size": group_size,
        "row_roots": len(roots),
        "visited_row_groups": rows * groups,
        "visited_endpoints": rows * groups * group_size * 2,
        "logical_bucket_sorts": int(logical_bucket_sorts.item()),
        "tensor_sort_calls": tensor_sort_calls,
        "queries": int(queries.item()),
        "rmq_levels": RMQ_LEVELS,
        "materialized_pairs": 0,
        "strict_safe": strict_safe,
        "timing_seconds": time.perf_counter() - started,
    }
    return {"protocol": PROTOCOL, "row_roots": roots, "stats": stats}
