"""Batched RMQ oracle for CIRO-V4 fixed-grid Young curvature envelopes."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping

import torch

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.certified_implicit_root_oracle import _legacy_transport_id, _stable_pair_id
from research_propagation.collect_ciro_curvature_rmq import _axis_min, _validate_curvature_inputs
from research_propagation.collect_ciro_full_root_rmq import (
    GROUP_SIZE,
    RMQ_LEVELS,
    _build_rmq,
    _lex_rank,
    _query_excluding_self,
    _rank_to_local,
)
from research_propagation.collect_ciro_full_root_streaming import (
    _bf16_deltas_by_code,
    _delta_lex_parts,
    _gather_by_local,
    _lex_less,
)


PROTOCOL = "ciro_grid_young_batched_rmq_oracle_v1"
RHO_GRID = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class GridYoungRootPair(CurvatureRootPair):
    rho: float = 1.0
    rho_index: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.rho)) or float(self.rho) <= 0.0:
            raise ValueError("rho must be finite positive")
        if int(self.rho_index) != self.rho_index or not 0 <= int(self.rho_index) < len(RHO_GRID):
            raise ValueError("rho_index must identify an entry in RHO_GRID")
        if not math.isclose(float(self.rho), float(RHO_GRID[int(self.rho_index)]), rel_tol=0.0, abs_tol=0.0):
            raise ValueError("rho must match RHO_GRID[rho_index]")

    def lex_key(self) -> tuple[float, float, str, int]:
        return (self.robust_cost, self.mean_cost, self.stable_pair_id, self.rho_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "module": self.module,
            "row": self.row,
            "group": self.group,
            "receiver_col": self.receiver_col,
            "supplier_col": self.supplier_col,
            "delta": self.delta,
            "fold_linear": list(self.fold_linear),
            "fold_quadratic_energy": list(self.fold_quadratic_energy),
            "fold_penalty": list(self.fold_penalty),
            "fold_majorized": list(self.fold_majorized),
            "robust_cost": self.robust_cost,
            "mean_cost": self.mean_cost,
            "stable_pair_id": self.stable_pair_id,
            "rho": self.rho,
            "rho_index": self.rho_index,
            "conflict_keys": list(self.conflict_keys),
        }


def _candidate_metrics(
    *,
    receiver_local: torch.Tensor,
    supplier_local: torch.Tensor,
    delta: torch.Tensor,
    term0: torch.Tensor,
    term1: torch.Tensor,
    energy0: torch.Tensor,
    energy1: torch.Tensor,
    betas: tuple[float, float],
    rho: float,
    strict_safe: bool,
) -> dict[str, torch.Tensor]:
    d = delta.unsqueeze(-1)
    d2_half = d.square() * 0.5
    valid = (supplier_local >= 0) & (supplier_local != receiver_local) & torch.isfinite(d)
    recv_t0 = _gather_by_local(term0, receiver_local)
    recv_t1 = _gather_by_local(term1, receiver_local)
    supp_t0 = _gather_by_local(term0, supplier_local)
    supp_t1 = _gather_by_local(term1, supplier_local)
    recv_e0 = _gather_by_local(energy0, receiver_local)
    recv_e1 = _gather_by_local(energy1, receiver_local)
    supp_e0 = _gather_by_local(energy0, supplier_local)
    supp_e1 = _gather_by_local(energy1, supplier_local)
    linear0 = d * (recv_t0 - supp_t0)
    linear1 = d * (recv_t1 - supp_t1)
    recv_coeff = 1.0 + float(rho)
    supp_coeff = 1.0 + 1.0 / float(rho)
    quadratic0 = d2_half * (recv_coeff * recv_e0 + supp_coeff * supp_e0)
    quadratic1 = d2_half * (recv_coeff * recv_e1 + supp_coeff * supp_e1)
    penalty0 = float(betas[0]) * quadratic0
    penalty1 = float(betas[1]) * quadratic1
    major0 = linear0 + penalty0
    major1 = linear1 + penalty1
    robust = torch.maximum(major0, major1)
    mean = (major0 + major1) / 2.0
    delta_sign, delta_low_bits = _delta_lex_parts(delta)
    delta_sign = delta_sign.unsqueeze(-1).expand_as(supplier_local)
    delta_low_bits = delta_low_bits.unsqueeze(-1).expand_as(supplier_local)
    valid = valid & torch.isfinite(major0) & torch.isfinite(major1)
    if strict_safe:
        valid = valid & (major0 < 0.0) & (major1 < 0.0)
    return {
        "valid": valid,
        "robust": robust,
        "mean": mean,
        "receiver": receiver_local,
        "supplier": supplier_local,
        "delta_sign": delta_sign,
        "delta_low_bits": delta_low_bits,
        "linear0": linear0,
        "linear1": linear1,
        "quadratic0": quadratic0,
        "quadratic1": quadratic1,
        "penalty0": penalty0,
        "penalty1": penalty1,
        "major0": major0,
        "major1": major1,
        "delta": d.expand_as(supplier_local),
    }


def _reduce_candidates(metrics: Mapping[str, torch.Tensor], *, group_size: int) -> dict[str, torch.Tensor]:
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
    any_valid = valid.any(dim=-1)

    def fold_value(name: str) -> torch.Tensor:
        value = _axis_min(metrics[name], mask, fill=inf)
        return torch.where(any_valid, value, torch.zeros_like(value))

    return {
        "valid": any_valid,
        "robust": best_robust,
        "mean": best_mean,
        "receiver": best_receiver,
        "supplier": best_supplier,
        "delta_sign": best_delta_sign,
        "delta_low_bits": best_delta_low_bits,
        "linear0": fold_value("linear0"),
        "linear1": fold_value("linear1"),
        "quadratic0": fold_value("quadratic0"),
        "quadratic1": fold_value("quadratic1"),
        "penalty0": fold_value("penalty0"),
        "penalty1": fold_value("penalty1"),
        "major0": fold_value("major0"),
        "major1": fold_value("major1"),
        "delta": fold_value("delta"),
    }


def batched_grid_young_w3_g128_row_chunk_oracle_rmq(
    *,
    module_name: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    group_size: int = GROUP_SIZE,
    strict_safe: bool = True,
) -> dict[str, Any]:
    """Compute one fixed-grid Young-envelope root per row."""

    started = time.perf_counter()
    rows, groups, group_size = _validate_curvature_inputs(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        group_size=group_size,
    )
    device = fold_terms.device
    codes = codes.to(device=device, dtype=torch.long)
    scales = scales.to(device=device)
    zeros = zeros.to(device=device)
    terms = fold_terms.to(device=device).float()
    energies = fold_energies.to(device=device).float()
    codes_g = codes.reshape(rows, groups, group_size)
    term0 = terms[0].reshape(rows, groups, group_size)
    term1 = terms[1].reshape(rows, groups, group_size)
    energy0 = energies[0].reshape(rows, groups, group_size)
    energy1 = energies[1].reshape(rows, groups, group_size)
    plus_delta_by_code, minus_delta_by_code = _bf16_deltas_by_code(scales=scales, zeros=zeros)
    minus_delta = minus_delta_by_code.gather(-1, codes_g.clamp(0, 7))
    finite_minus = torch.isfinite(minus_delta)
    local = torch.arange(group_size, device=device, dtype=torch.long).view(1, 1, group_size).expand(rows, groups, group_size)
    z_positions = local

    row_best: dict[str, torch.Tensor] | None = None
    stats_acc = {
        "logical_bucket_sorts": 0,
        "queries": 0,
        "tensor_sort_calls": 0,
    }
    for rho_index, rho in enumerate(RHO_GRID):
        fixed = _fixed_rho_group_roots(
            rho=rho,
            betas=betas,
            codes_g=codes_g,
            term0=term0,
            term1=term1,
            energy0=energy0,
            energy1=energy1,
            plus_delta_by_code=plus_delta_by_code,
            minus_delta=minus_delta,
            finite_minus=finite_minus,
            local=local,
            z_positions=z_positions,
            rows=rows,
            groups=groups,
            group_size=group_size,
            strict_safe=strict_safe,
        )
        for key in stats_acc:
            stats_acc[key] += int(fixed["stats"][key])
        fixed_row = _reduce_groups(
            best_robust=fixed["robust"],
            best_mean=fixed["mean"],
            best_recv=fixed["receiver"],
            best_supp=fixed["supplier"],
            best_delta_sign=fixed["delta_sign"],
            best_delta_low_bits=fixed["delta_low_bits"],
            best_linear0=fixed["linear0"],
            best_linear1=fixed["linear1"],
            best_quadratic0=fixed["quadratic0"],
            best_quadratic1=fixed["quadratic1"],
            best_penalty0=fixed["penalty0"],
            best_penalty1=fixed["penalty1"],
            best_major0=fixed["major0"],
            best_major1=fixed["major1"],
            best_delta=fixed["delta"],
            rows=rows,
            groups=groups,
            group_size=group_size,
            device=device,
        )
        fixed_row["rho_index"] = torch.full((rows,), rho_index, dtype=torch.long, device=device)
        fixed_row["rho"] = torch.full((rows,), float(rho), dtype=torch.float32, device=device)
        row_best = fixed_row if row_best is None else _merge_rho_rows(row_best, fixed_row)

    assert row_best is not None
    roots = _materialize_roots(
        module_name=module_name,
        row_start=row_start,
        row_best=row_best,
        group_size=group_size,
        betas=betas,
    )
    stats = {
        "protocol": PROTOCOL,
        "rows": rows,
        "groups": groups,
        "group_size": group_size,
        "rho_grid": list(RHO_GRID),
        "row_roots": len(roots),
        "visited_row_groups": rows * groups,
        "visited_endpoints": rows * groups * group_size * 2 * len(RHO_GRID),
        "logical_bucket_sorts": stats_acc["logical_bucket_sorts"],
        "tensor_sort_calls": stats_acc["tensor_sort_calls"],
        "queries": stats_acc["queries"],
        "rmq_levels": RMQ_LEVELS,
        "materialized_pairs": 0,
        "strict_safe": strict_safe,
        "betas": [float(betas[0]), float(betas[1])],
        "rho1_in_grid": True,
        "grid_envelope_nonworse_than_rho1_by_construction": True,
        "timing_seconds": time.perf_counter() - started,
    }
    return {"protocol": PROTOCOL, "row_roots": roots, "stats": stats}


def _fixed_rho_group_roots(
    *,
    rho: float,
    betas: tuple[float, float],
    codes_g: torch.Tensor,
    term0: torch.Tensor,
    term1: torch.Tensor,
    energy0: torch.Tensor,
    energy1: torch.Tensor,
    plus_delta_by_code: torch.Tensor,
    minus_delta: torch.Tensor,
    finite_minus: torch.Tensor,
    local: torch.Tensor,
    z_positions: torch.Tensor,
    rows: int,
    groups: int,
    group_size: int,
    strict_safe: bool,
) -> dict[str, Any]:
    device = term0.device
    shape = (rows, groups)
    inf = torch.full(shape, float("inf"), device=device)
    best = {
        "robust": inf.clone(),
        "mean": inf.clone(),
        "receiver": torch.full(shape, group_size, dtype=torch.long, device=device),
        "supplier": torch.full(shape, group_size, dtype=torch.long, device=device),
        "delta_sign": torch.full(shape, 2, dtype=torch.long, device=device),
        "delta_low_bits": torch.full(shape, 0x7FFFFFFFFFFFFFFF, dtype=torch.long, device=device),
        "linear0": torch.zeros(shape, dtype=torch.float32, device=device),
        "linear1": torch.zeros(shape, dtype=torch.float32, device=device),
        "quadratic0": torch.zeros(shape, dtype=torch.float32, device=device),
        "quadratic1": torch.zeros(shape, dtype=torch.float32, device=device),
        "penalty0": torch.zeros(shape, dtype=torch.float32, device=device),
        "penalty1": torch.zeros(shape, dtype=torch.float32, device=device),
        "major0": torch.zeros(shape, dtype=torch.float32, device=device),
        "major1": torch.zeros(shape, dtype=torch.float32, device=device),
        "delta": torch.zeros(shape, dtype=torch.float32, device=device),
    }
    logical_bucket_sorts = torch.zeros((), dtype=torch.long, device=device)
    queries = torch.zeros((), dtype=torch.long, device=device)
    tensor_sort_calls = 0
    recv_coeff = 1.0 + float(rho)
    supp_coeff = 1.0 + 1.0 / float(rho)
    for receiver_code in range(7):
        delta = plus_delta_by_code[..., receiver_code]
        d2_half = delta.square().unsqueeze(-1) * 0.5
        receiver_valid = codes_g == receiver_code
        valid_delta = torch.isfinite(delta) & (delta != 0.0)
        supplier_valid = (codes_g > 0) & finite_minus & valid_delta.unsqueeze(-1) & (minus_delta == -delta.unsqueeze(-1))
        supplier_bucket_exists = supplier_valid.any(dim=-1)
        receiver_bucket_rg = (receiver_valid & valid_delta.unsqueeze(-1)).any(dim=-1)
        logical_bucket_sorts += (receiver_bucket_rg & supplier_bucket_exists).sum()
        receiver_query_valid = receiver_valid & valid_delta.unsqueeze(-1) & supplier_bucket_exists.unsqueeze(-1)
        queries += receiver_query_valid.sum()
        tensor_sort_calls += 1

        b0 = -delta.unsqueeze(-1) * term0 + float(betas[0]) * d2_half * supp_coeff * energy0
        b1 = -delta.unsqueeze(-1) * term1 + float(betas[1]) * d2_half * supp_coeff * energy1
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

        a0 = delta.unsqueeze(-1) * term0 + float(betas[0]) * d2_half * recv_coeff * energy0
        a1 = delta.unsqueeze(-1) * term1 + float(betas[1]) * d2_half * recv_coeff * energy1
        split = torch.searchsorted(z_sorted.contiguous(), (-(a0 - a1)).contiguous(), right=True)
        left = torch.zeros_like(split)
        right = torch.full_like(split, group_size)
        prefix_rank_selected = _query_excluding_self(
            table=prefix_table,
            left=left,
            right=split,
            receiver_local=local,
            self_zpos=self_zpos,
            self_is_supplier=supplier_valid,
        )
        suffix_rank_selected = _query_excluding_self(
            table=suffix_table,
            left=split,
            right=right,
            receiver_local=local,
            self_zpos=self_zpos,
            self_is_supplier=supplier_valid,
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
        candidate_metrics = _candidate_metrics(
            receiver_local=torch.cat([local, local], dim=-1),
            supplier_local=torch.cat([prefix_local, suffix_local], dim=-1),
            delta=delta,
            term0=term0,
            term1=term1,
            energy0=energy0,
            energy1=energy1,
            betas=betas,
            rho=rho,
            strict_safe=strict_safe,
        )
        code_best = _reduce_candidates(candidate_metrics, group_size=group_size)
        better = code_best["valid"] & _lex_less(
            robust=code_best["robust"],
            mean=code_best["mean"],
            delta_sign=code_best["delta_sign"],
            delta_low_bits=code_best["delta_low_bits"],
            recv=code_best["receiver"],
            supp=code_best["supplier"],
            best_robust=best["robust"],
            best_mean=best["mean"],
            best_delta_sign=best["delta_sign"],
            best_delta_low_bits=best["delta_low_bits"],
            best_recv=best["receiver"],
            best_supp=best["supplier"],
        )
        for key in (
            "robust",
            "mean",
            "receiver",
            "supplier",
            "delta_sign",
            "delta_low_bits",
            "linear0",
            "linear1",
            "quadratic0",
            "quadratic1",
            "penalty0",
            "penalty1",
            "major0",
            "major1",
            "delta",
        ):
            best[key] = torch.where(better, code_best[key], best[key])
    best["stats"] = {
        "logical_bucket_sorts": int(logical_bucket_sorts.item()),
        "queries": int(queries.item()),
        "tensor_sort_calls": tensor_sort_calls,
    }
    return best


def _reduce_groups(
    *,
    best_robust: torch.Tensor,
    best_mean: torch.Tensor,
    best_recv: torch.Tensor,
    best_supp: torch.Tensor,
    best_delta_sign: torch.Tensor,
    best_delta_low_bits: torch.Tensor,
    best_linear0: torch.Tensor,
    best_linear1: torch.Tensor,
    best_quadratic0: torch.Tensor,
    best_quadratic1: torch.Tensor,
    best_penalty0: torch.Tensor,
    best_penalty1: torch.Tensor,
    best_major0: torch.Tensor,
    best_major1: torch.Tensor,
    best_delta: torch.Tensor,
    rows: int,
    groups: int,
    group_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    row = {
        "robust": torch.full((rows,), float("inf"), device=device),
        "mean": torch.full((rows,), float("inf"), device=device),
        "group": torch.full((rows,), groups, dtype=torch.long, device=device),
        "receiver": torch.full((rows,), group_size, dtype=torch.long, device=device),
        "supplier": torch.full((rows,), group_size, dtype=torch.long, device=device),
        "delta_sign": torch.full((rows,), 2, dtype=torch.long, device=device),
        "delta_low_bits": torch.full((rows,), 0x7FFFFFFFFFFFFFFF, dtype=torch.long, device=device),
        "linear0": torch.zeros((rows,), dtype=torch.float32, device=device),
        "linear1": torch.zeros((rows,), dtype=torch.float32, device=device),
        "quadratic0": torch.zeros((rows,), dtype=torch.float32, device=device),
        "quadratic1": torch.zeros((rows,), dtype=torch.float32, device=device),
        "penalty0": torch.zeros((rows,), dtype=torch.float32, device=device),
        "penalty1": torch.zeros((rows,), dtype=torch.float32, device=device),
        "major0": torch.zeros((rows,), dtype=torch.float32, device=device),
        "major1": torch.zeros((rows,), dtype=torch.float32, device=device),
        "delta": torch.zeros((rows,), dtype=torch.float32, device=device),
    }
    for group in range(groups):
        group_tensor = torch.full((rows,), group, dtype=torch.long, device=device)
        better = _row_group_less(
            robust=best_robust[:, group],
            mean=best_mean[:, group],
            group=group_tensor,
            delta_sign=best_delta_sign[:, group],
            delta_low_bits=best_delta_low_bits[:, group],
            recv=best_recv[:, group],
            supp=best_supp[:, group],
            row=row,
        )
        row["robust"] = torch.where(better, best_robust[:, group], row["robust"])
        row["mean"] = torch.where(better, best_mean[:, group], row["mean"])
        row["group"] = torch.where(better, group_tensor, row["group"])
        row["receiver"] = torch.where(better, best_recv[:, group], row["receiver"])
        row["supplier"] = torch.where(better, best_supp[:, group], row["supplier"])
        row["delta_sign"] = torch.where(better, best_delta_sign[:, group], row["delta_sign"])
        row["delta_low_bits"] = torch.where(better, best_delta_low_bits[:, group], row["delta_low_bits"])
        row["linear0"] = torch.where(better, best_linear0[:, group], row["linear0"])
        row["linear1"] = torch.where(better, best_linear1[:, group], row["linear1"])
        row["quadratic0"] = torch.where(better, best_quadratic0[:, group], row["quadratic0"])
        row["quadratic1"] = torch.where(better, best_quadratic1[:, group], row["quadratic1"])
        row["penalty0"] = torch.where(better, best_penalty0[:, group], row["penalty0"])
        row["penalty1"] = torch.where(better, best_penalty1[:, group], row["penalty1"])
        row["major0"] = torch.where(better, best_major0[:, group], row["major0"])
        row["major1"] = torch.where(better, best_major1[:, group], row["major1"])
        row["delta"] = torch.where(better, best_delta[:, group], row["delta"])
    return row


def _row_group_less(
    *,
    robust: torch.Tensor,
    mean: torch.Tensor,
    group: torch.Tensor,
    delta_sign: torch.Tensor,
    delta_low_bits: torch.Tensor,
    recv: torch.Tensor,
    supp: torch.Tensor,
    row: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    return (
        (robust < row["robust"])
        | ((robust == row["robust"]) & (mean < row["mean"]))
        | ((robust == row["robust"]) & (mean == row["mean"]) & (group < row["group"]))
        | ((robust == row["robust"]) & (mean == row["mean"]) & (group == row["group"]) & (delta_sign < row["delta_sign"]))
        | (
            (robust == row["robust"])
            & (mean == row["mean"])
            & (group == row["group"])
            & (delta_sign == row["delta_sign"])
            & (delta_low_bits < row["delta_low_bits"])
        )
        | (
            (robust == row["robust"])
            & (mean == row["mean"])
            & (group == row["group"])
            & (delta_sign == row["delta_sign"])
            & (delta_low_bits == row["delta_low_bits"])
            & (recv < row["receiver"])
        )
        | (
            (robust == row["robust"])
            & (mean == row["mean"])
            & (group == row["group"])
            & (delta_sign == row["delta_sign"])
            & (delta_low_bits == row["delta_low_bits"])
            & (recv == row["receiver"])
            & (supp < row["supplier"])
        )
    )


def _merge_rho_rows(current: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    better = (
        (candidate["robust"] < current["robust"])
        | ((candidate["robust"] == current["robust"]) & (candidate["mean"] < current["mean"]))
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] < current["group"])
        )
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] == current["group"])
            & (candidate["delta_sign"] < current["delta_sign"])
        )
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] == current["group"])
            & (candidate["delta_sign"] == current["delta_sign"])
            & (candidate["delta_low_bits"] < current["delta_low_bits"])
        )
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] == current["group"])
            & (candidate["delta_sign"] == current["delta_sign"])
            & (candidate["delta_low_bits"] == current["delta_low_bits"])
            & (candidate["receiver"] < current["receiver"])
        )
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] == current["group"])
            & (candidate["delta_sign"] == current["delta_sign"])
            & (candidate["delta_low_bits"] == current["delta_low_bits"])
            & (candidate["receiver"] == current["receiver"])
            & (candidate["supplier"] < current["supplier"])
        )
        | (
            (candidate["robust"] == current["robust"])
            & (candidate["mean"] == current["mean"])
            & (candidate["group"] == current["group"])
            & (candidate["delta_sign"] == current["delta_sign"])
            & (candidate["delta_low_bits"] == current["delta_low_bits"])
            & (candidate["receiver"] == current["receiver"])
            & (candidate["supplier"] == current["supplier"])
            & (candidate["rho_index"] < current["rho_index"])
        )
    )
    return {key: torch.where(better, candidate[key], current[key]) for key in current}


def _materialize_roots(
    *,
    module_name: str,
    row_start: int,
    row_best: Mapping[str, torch.Tensor],
    group_size: int,
    betas: tuple[float, float],
) -> list[GridYoungRootPair]:
    roots: list[GridYoungRootPair] = []
    finite_rows = torch.nonzero(torch.isfinite(row_best["robust"].detach().cpu()), as_tuple=False).flatten().tolist()
    for local_row in finite_rows:
        row = int(row_start) + int(local_row)
        group = int(row_best["group"][local_row].detach().cpu())
        recv_local = int(row_best["receiver"][local_row].detach().cpu())
        supp_local = int(row_best["supplier"][local_row].detach().cpu())
        receiver_col = group * group_size + recv_local
        supplier_col = group * group_size + supp_local
        delta_value = float(row_best["delta"][local_row].detach().cpu())
        linear = (
            float(row_best["linear0"][local_row].detach().cpu()),
            float(row_best["linear1"][local_row].detach().cpu()),
        )
        quadratic = (
            float(row_best["quadratic0"][local_row].detach().cpu()),
            float(row_best["quadratic1"][local_row].detach().cpu()),
        )
        major = (
            linear[0] + float(betas[0]) * quadratic[0],
            linear[1] + float(betas[1]) * quadratic[1],
        )
        penalty = (
            float(betas[0]) * quadratic[0],
            float(betas[1]) * quadratic[1],
        )
        roots.append(
            GridYoungRootPair(
                id=_legacy_transport_id(module_name, row, group, receiver_col, supplier_col),
                module=module_name,
                row=row,
                group=group,
                receiver_col=receiver_col,
                supplier_col=supplier_col,
                delta=delta_value,
                fold_linear=linear,
                fold_quadratic_energy=quadratic,
                fold_penalty=penalty,
                fold_majorized=major,
                robust_cost=max(major),
                mean_cost=sum(major) / 2.0,
                stable_pair_id=_stable_pair_id(module_name, row, group, delta_value, receiver_col, supplier_col),
                rho=float(row_best["rho"][local_row].detach().cpu()),
                rho_index=int(row_best["rho_index"][local_row].detach().cpu()),
            )
        )
    return roots
