"""CIRO-V7 exact-heap certificate cascade for Grid-Young row roots.

V7 is a CPU-only proposal core.  It keeps a single exact ``B+1`` heap as the
only certificate source and uses two conservative lower-bound stages only after
that heap is full.  No candidate matrices, witness heaps, model objects, or
quality certificates are materialized here.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Mapping, Sequence

import torch

from research_propagation.certified_implicit_root_oracle import _legacy_transport_id, _stable_pair_id, json_sha256
from research_propagation.collect_ciro_curvature_rmq import _axis_min, _validate_curvature_inputs
from research_propagation.collect_ciro_full_root_streaming import _bf16_deltas_by_code
from research_propagation.collect_ciro_grid_young_rmq import (
    GROUP_SIZE,
    RHO_GRID,
    GridYoungRootPair,
    batched_grid_young_w3_g128_row_chunk_oracle_rmq,
)


PROTOCOL = "ciro_exact_heap_certificate_cascade_v1"
PRUNE_GUARD_ATOL = 1.0e-5
PRUNE_GUARD_RTOL = 1.0e-10
CHEAP_ALPHA_GRID = (0.5,)
TIGHT_ALPHA_GRID = (1.0, 0.0, 0.5)


def _heap_key(root: GridYoungRootPair) -> tuple[float, float, str]:
    return (float(root.robust_cost), float(root.mean_cost), str(root.stable_pair_id))


@dataclass(frozen=True)
class _Retained:
    key: tuple[float, float, str]
    root: GridYoungRootPair

    def __lt__(self, other: "_Retained") -> bool:
        return self.key > other.key


@dataclass(frozen=True)
class _BoundRows:
    lower: torch.Tensor
    has_self_excluded_legal: torch.Tensor
    objectives: torch.Tensor
    endpoint_reductions: torch.Tensor


def _pack_bound_rows_for_host(bounds: _BoundRows) -> torch.Tensor:
    """Transfer lower/legal/accounting to host in one synchronization point."""

    rows = int(bounds.lower.shape[0])
    objectives = bounds.objectives.to(dtype=torch.float64).expand(rows)
    reductions = bounds.endpoint_reductions.to(dtype=torch.float64).expand(rows)
    return torch.stack(
        [
            bounds.lower.to(dtype=torch.float64),
            bounds.has_self_excluded_legal.to(dtype=torch.float64),
            objectives,
            reductions,
        ],
        dim=1,
    ).detach().cpu()


class ExactHeapCertificateCascadeTopB:
    """Streaming V7 state with a single exact ``B+1`` certificate heap."""

    def __init__(self, *, budget: int):
        if int(budget) != budget or int(budget) <= 0:
            raise ValueError("budget must be a positive integer")
        self.budget = int(budget)
        self.capacity = self.budget + 1
        self._exact_heap: list[_Retained] = []
        self._intervals_by_module: dict[str, list[tuple[int, int]]] = {}
        self._physical_to_module: dict[int, str] = {}
        self._module_to_physical: dict[str, int] = {}
        self._sealed_result: dict[str, Any] | None = None

        self.rows_total = 0
        self.total_chunks = 0
        self.rows_no_self_excluded_legal = 0
        self.rows_pruned = 0
        self.rows_exact = 0
        self.warmstart_exact_rows = 0
        self.warmstart_exact_chunks = 0
        self.stage3_exact_rows = 0
        self.stage3_exact_chunks = 0
        self.cheap_evaluated_rows = 0
        self.cheap_pruned_rows = 0
        self.cheap_survivor_rows = 0
        self.cheap_scalar_objectives = 0
        self.cheap_endpoint_reductions = 0
        self.tight_evaluated_rows = 0
        self.tight_pruned_rows = 0
        self.tight_survivor_rows = 0
        self.tight_scalar_objectives = 0
        self.tight_endpoint_reductions = 0
        self.logical_exact_rmq_rows = 0
        self.logical_exact_rmq_tensor_sort_calls = 0
        self.logical_exact_rmq_queries = 0
        self.exact_heap_peak = 0
        self.min_pruned_margin: float | None = None
        self.min_guard_adjusted_pruned_margin: float | None = None
        self.min_prune_tau: float | None = None
        self.max_prune_tau: float | None = None

    def add_chunk(
        self,
        *,
        module_name: str,
        physical_module_id: int,
        row_start: int,
        codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        fold_terms: torch.Tensor,
        fold_energies: torch.Tensor,
        betas: tuple[float, float],
        strict_safe: bool = True,
    ) -> None:
        """Route one row chunk through warm-start, cheap, tight, and exact stages."""

        if self._sealed_result is not None:
            raise ValueError("cannot add chunks after finalize")
        if not strict_safe:
            raise ValueError("V7 cascade requires strict_safe=True")
        module_name = str(module_name)
        physical_id = _require_int(physical_module_id, "physical_module_id")
        row_start = _require_int(row_start, "row_start")
        if row_start < 0:
            raise ValueError("row_start must be nonnegative")
        rows, _groups, _group_size = _validate_curvature_inputs(
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            group_size=GROUP_SIZE,
        )
        row_stop = row_start + rows
        self._validate_no_state_conflict(
            module_name=module_name,
            physical_module_id=physical_id,
            row_start=row_start,
            row_stop=row_stop,
        )

        self._physical_to_module[physical_id] = module_name
        self._module_to_physical[module_name] = physical_id
        self._intervals_by_module.setdefault(module_name, []).append((row_start, row_stop))
        self.rows_total += rows
        self.total_chunks += 1

        if len(self._exact_heap) < self.capacity:
            self.warmstart_exact_chunks += 1
            self.warmstart_exact_rows += rows
            self._exact_replay_rows(
                module_name=module_name,
                row_start=row_start,
                local_rows=list(range(rows)),
                codes=codes,
                scales=scales,
                zeros=zeros,
                fold_terms=fold_terms,
                fold_energies=fold_energies,
                betas=betas,
            )
            return

        tau = float(self._exact_heap[0].key[0])
        cheap = _cheap_a1_bounds_tensorized(
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=strict_safe,
        )
        cheap_packed = _pack_bound_rows_for_host(cheap)
        cheap_lower = cheap_packed[:, 0]
        cheap_has_legal = cheap_packed[:, 1].to(torch.bool)
        self.cheap_evaluated_rows += rows
        self.cheap_scalar_objectives += int(cheap_packed[0, 2])
        self.cheap_endpoint_reductions += int(cheap_packed[0, 3])

        tight_local_rows: list[int] = []
        for local_row in range(rows):
            if not bool(cheap_has_legal[local_row]):
                self.rows_no_self_excluded_legal += 1
                continue
            lower = float(cheap_lower[local_row])
            if not math.isfinite(lower):
                raise ValueError("cheap lower bound for structurally legal row must be finite")
            if self._strictly_prunable(lower=lower, tau=tau):
                self.cheap_pruned_rows += 1
                self.rows_pruned += 1
            else:
                tight_local_rows.append(local_row)
        self.cheap_survivor_rows += len(tight_local_rows)

        if not tight_local_rows:
            return

        subset = torch.as_tensor(tight_local_rows, dtype=torch.long, device=codes.device)
        tight = _tight_a3_bounds_tensorized(
            codes=codes.index_select(0, subset),
            scales=scales.index_select(0, subset),
            zeros=zeros.index_select(0, subset),
            fold_terms=fold_terms.index_select(1, subset.to(device=fold_terms.device)),
            fold_energies=fold_energies.index_select(1, subset.to(device=fold_energies.device)),
            betas=betas,
            strict_safe=strict_safe,
        )
        tight_packed = _pack_bound_rows_for_host(tight)
        tight_lower = tight_packed[:, 0]
        tight_has_legal = tight_packed[:, 1].to(torch.bool)
        self.tight_evaluated_rows += len(tight_local_rows)
        self.tight_scalar_objectives += int(tight_packed[0, 2])
        self.tight_endpoint_reductions += int(tight_packed[0, 3])

        exact_local_rows: list[int] = []
        for dense_row, original_local_row in enumerate(tight_local_rows):
            if not bool(tight_has_legal[dense_row]):
                self.rows_no_self_excluded_legal += 1
                continue
            lower = float(tight_lower[dense_row])
            if not math.isfinite(lower):
                raise ValueError("tight lower bound for structurally legal row must be finite")
            if self._strictly_prunable(lower=lower, tau=tau):
                self.tight_pruned_rows += 1
                self.rows_pruned += 1
            else:
                exact_local_rows.append(original_local_row)
        self.tight_survivor_rows += len(exact_local_rows)

        if exact_local_rows:
            self.stage3_exact_chunks += 1
            self.stage3_exact_rows += len(exact_local_rows)
            self._exact_replay_rows(
                module_name=module_name,
                row_start=row_start,
                local_rows=exact_local_rows,
                codes=codes,
                scales=scales,
                zeros=zeros,
                fold_terms=fold_terms,
                fold_energies=fold_energies,
                betas=betas,
            )

    def finalize(self) -> dict[str, Any]:
        if self._sealed_result is not None:
            return self._sealed_result
        if len(self._exact_heap) < self.capacity:
            raise ValueError("not enough exact roots to form B+1 certificate")
        retained = sorted((item.root for item in self._exact_heap), key=_heap_key)
        selected = retained[: self.budget]
        threshold_b = _heap_key(selected[-1])
        threshold_b_plus_1 = _heap_key(retained[self.budget])
        selected_ids = [root.id for root in selected]
        receipt = {
            "protocol": PROTOCOL,
            "budget": self.budget,
            "selected_count": len(selected),
            "rows_total": self.rows_total,
            "total_chunks": self.total_chunks,
            "rows_no_self_excluded_legal": self.rows_no_self_excluded_legal,
            "rows_no_structural_legal": self.rows_no_self_excluded_legal,
            "rows_pruned": self.rows_pruned,
            "rows_exact": self.rows_exact,
            "warmstart_exact_rows": self.warmstart_exact_rows,
            "warmstart_exact_chunks": self.warmstart_exact_chunks,
            "stage3_exact_rows": self.stage3_exact_rows,
            "stage3_exact_chunks": self.stage3_exact_chunks,
            "cheap_evaluated_rows": self.cheap_evaluated_rows,
            "cheap_pruned_rows": self.cheap_pruned_rows,
            "cheap_survivor_rows": self.cheap_survivor_rows,
            "cheap_scalar_objectives": self.cheap_scalar_objectives,
            "cheap_endpoint_reductions": self.cheap_endpoint_reductions,
            "cheap_alpha_grid": list(CHEAP_ALPHA_GRID),
            "cheap_bound": "A1_alpha_0p5_mean_linear_no_penalty",
            "tight_evaluated_rows": self.tight_evaluated_rows,
            "tight_pruned_rows": self.tight_pruned_rows,
            "tight_survivor_rows": self.tight_survivor_rows,
            "tight_scalar_objectives": self.tight_scalar_objectives,
            "tight_endpoint_reductions": self.tight_endpoint_reductions,
            "tight_alpha_grid": list(TIGHT_ALPHA_GRID),
            "tight_rho_grid": list(RHO_GRID),
            "tight_bound": "A3_rho_aware_q0_q1_mean_no_witness",
            "logical_exact_rmq_rows": self.logical_exact_rmq_rows,
            "logical_exact_rmq_tensor_sort_calls": self.logical_exact_rmq_tensor_sort_calls,
            "logical_exact_rmq_queries": self.logical_exact_rmq_queries,
            "exact_heap_peak": self.exact_heap_peak,
            "max_persistent_root_records": self.exact_heap_peak,
            "persistent_root_record_bound": self.capacity,
            "min_pruned_margin": self.min_pruned_margin,
            "min_guard_adjusted_pruned_margin": self.min_guard_adjusted_pruned_margin,
            "min_prune_tau": self.min_prune_tau,
            "max_prune_tau": self.max_prune_tau,
            "prune_guard_atol": PRUNE_GUARD_ATOL,
            "prune_guard_rtol": PRUNE_GUARD_RTOL,
            "physical_modules_seen": len(self._physical_to_module),
            "logical_modules_seen": len(self._module_to_physical),
            "materialized_pairs": 0,
            "materialized_pair_tensors": 0,
            "materialized_models": 0,
            "materialized_pairs0": True,
            "strict_safe_only": True,
            "witness_heap": False,
            "quality_certificate": False,
            "local_curvature_surrogate_only": True,
            "transformer_nll_certificate": False,
            "threshold_B": list(threshold_b),
            "threshold_B_plus_1": list(threshold_b_plus_1),
            "selected_ids_sha256": json_sha256(selected_ids),
            "exact_top_b_claimed": True,
            "exact_top_b_reason": "lower_bound_pruned_rows_strictly_above_exact_heap_tau",
        }
        self._sealed_result = {
            "protocol": PROTOCOL,
            "selected": selected,
            "selected_ids": selected_ids,
            "receipt": receipt,
            "certificate": {
                "proof_version": "v7_exact_heap_cascade_v1",
                "threshold_B": list(threshold_b),
                "threshold_B_plus_1": list(threshold_b_plus_1),
                "exact_top_b_claimed": True,
                "strict_prune_only": True,
                "tau_source": "single_exact_heap_B_plus_1",
                "cheap_bound": "A1_alpha_0p5_mean_linear_no_penalty",
                "tight_bound": "A3_rho_aware_q0_q1_mean_no_witness",
                "pruned_count": self.rows_pruned,
                "min_pruned_margin": self.min_pruned_margin,
                "min_guard_adjusted_pruned_margin": self.min_guard_adjusted_pruned_margin,
                "exact_unpruned_rows_replayed_by_v4": True,
                "transformer_nll_certificate": False,
            },
        }
        return self._sealed_result

    def _exact_replay_rows(
        self,
        *,
        module_name: str,
        row_start: int,
        local_rows: Sequence[int],
        codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        fold_terms: torch.Tensor,
        fold_energies: torch.Tensor,
        betas: tuple[float, float],
    ) -> None:
        local_rows = list(local_rows)
        if not local_rows:
            return
        subset_codes = torch.as_tensor(local_rows, dtype=torch.long, device=codes.device)
        subset_terms = torch.as_tensor(local_rows, dtype=torch.long, device=fold_terms.device)
        exact = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
            module_name=module_name,
            row_start=0,
            codes=codes.index_select(0, subset_codes),
            scales=scales.index_select(0, subset_codes),
            zeros=zeros.index_select(0, subset_codes),
            fold_terms=fold_terms.index_select(1, subset_terms),
            fold_energies=fold_energies.index_select(1, subset_terms),
            betas=betas,
            strict_safe=True,
        )
        self.rows_exact += len(local_rows)
        self.logical_exact_rmq_rows += len(local_rows)
        self.logical_exact_rmq_tensor_sort_calls += int(exact["stats"].get("tensor_sort_calls", 0))
        self.logical_exact_rmq_queries += int(exact["stats"].get("queries", 0))
        row_map = {dense_row: row_start + local_row for dense_row, local_row in enumerate(local_rows)}
        for root in exact["row_roots"]:
            self._offer(_rebase_root(root, module_name=module_name, row=row_map[root.row]))

    def _strictly_prunable(self, *, lower: float, tau: float) -> bool:
        if not math.isfinite(lower) or not math.isfinite(tau):
            raise ValueError("lower bound and tau must be finite")
        guard = _prune_guard(lower, tau)
        margin = lower - tau
        adjusted_margin = margin - guard
        if not math.isfinite(guard) or not math.isfinite(margin) or not math.isfinite(adjusted_margin):
            raise ValueError("prune guard and margins must be finite")
        if adjusted_margin > 0.0:
            self.min_pruned_margin = margin if self.min_pruned_margin is None else min(self.min_pruned_margin, margin)
            self.min_guard_adjusted_pruned_margin = (
                adjusted_margin
                if self.min_guard_adjusted_pruned_margin is None
                else min(self.min_guard_adjusted_pruned_margin, adjusted_margin)
            )
            self.min_prune_tau = tau if self.min_prune_tau is None else min(self.min_prune_tau, tau)
            self.max_prune_tau = tau if self.max_prune_tau is None else max(self.max_prune_tau, tau)
            return True
        return False

    def _validate_no_state_conflict(
        self,
        *,
        module_name: str,
        physical_module_id: int,
        row_start: int,
        row_stop: int,
    ) -> None:
        previous_module = self._physical_to_module.get(physical_module_id)
        if previous_module is not None and previous_module != module_name:
            raise ValueError("physical module id already registered under a different logical module name")
        previous_physical = self._module_to_physical.get(module_name)
        if previous_physical is not None and previous_physical != physical_module_id:
            raise ValueError("logical module already registered under a different physical module id")
        for old_start, old_stop in self._intervals_by_module.get(module_name, []):
            if row_start < old_stop and old_start < row_stop:
                raise ValueError("overlapping row chunk for module")

    def _offer(self, root: GridYoungRootPair) -> None:
        item = _Retained(_heap_key(root), root)
        if len(self._exact_heap) < self.capacity:
            heapq.heappush(self._exact_heap, item)
        elif item.key < self._exact_heap[0].key:
            heapq.heapreplace(self._exact_heap, item)
        self.exact_heap_peak = max(self.exact_heap_peak, len(self._exact_heap))


def exact_heap_certificate_cascade_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    budget: int,
) -> dict[str, Any]:
    state = ExactHeapCertificateCascadeTopB(budget=budget)
    for chunk in chunks:
        state.add_chunk(**chunk)
    return state.finalize()


def _cheap_a1_bounds_tensorized(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    strict_safe: bool,
) -> _BoundRows:
    del strict_safe
    rows, groups, group_size = _validate_curvature_inputs(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        group_size=GROUP_SIZE,
    )
    device = fold_terms.device
    codes_d, scales_d, zeros_d, terms, _energies = _prepare_tensors(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        device=device,
    )
    del _energies
    codes_g = codes_d.reshape(rows, groups, group_size)
    term0 = terms[0].reshape(rows, groups, group_size)
    term1 = terms[1].reshape(rows, groups, group_size)
    local = torch.arange(group_size, device=device, dtype=torch.long).view(1, 1, group_size).expand(rows, groups, group_size)
    plus_delta_by_code, minus_delta_by_code = _bf16_deltas_by_code(scales=scales_d, zeros=zeros_d)
    plus_delta_by_code = plus_delta_by_code.to(torch.float64)
    minus_delta_by_code = minus_delta_by_code.to(torch.float64)
    minus_delta = minus_delta_by_code.gather(-1, codes_g.clamp(0, 7))
    finite_minus = torch.isfinite(minus_delta)
    row_lower = torch.full((rows,), float("inf"), device=device, dtype=torch.float64)
    row_has_legal = torch.zeros((rows,), device=device, dtype=torch.bool)
    objectives = torch.zeros((), device=device, dtype=torch.long)
    endpoint_reductions = torch.zeros((), device=device, dtype=torch.long)
    for receiver_code in range(7):
        delta = plus_delta_by_code[..., receiver_code]
        valid_delta = torch.isfinite(delta) & (delta != 0.0)
        receiver_valid = (codes_g == receiver_code) & valid_delta.unsqueeze(-1)
        supplier_valid = (codes_g > 0) & finite_minus & valid_delta.unsqueeze(-1) & (minus_delta == -delta.unsqueeze(-1))
        d = delta.unsqueeze(-1)
        receiver_value = 0.5 * d * (term0 + term1)
        supplier_value = -0.5 * d * (term0 + term1)
        result = _objective_minima(
            receiver_valid=receiver_valid,
            supplier_valid=supplier_valid,
            receiver_value=receiver_value,
            supplier_value=supplier_value,
            local=local,
            group_size=group_size,
        )
        group_lower = result["value"]
        row_lower = torch.minimum(row_lower, group_lower.min(dim=-1).values)
        row_has_legal |= result["valid"].any(dim=-1)
        objectives = objectives + result["valid"].sum()
        endpoint_reductions = endpoint_reductions + result["endpoint_reductions"].sum()
    return _BoundRows(
        lower=row_lower,
        has_self_excluded_legal=row_has_legal,
        objectives=objectives,
        endpoint_reductions=endpoint_reductions,
    )


def _tight_a3_bounds_tensorized(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    strict_safe: bool,
) -> _BoundRows:
    del strict_safe
    rows, groups, group_size = _validate_curvature_inputs(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        betas=betas,
        group_size=GROUP_SIZE,
    )
    device = fold_terms.device
    codes_d, scales_d, zeros_d, terms, energies = _prepare_tensors(
        codes=codes,
        scales=scales,
        zeros=zeros,
        fold_terms=fold_terms,
        fold_energies=fold_energies,
        device=device,
    )
    codes_g = codes_d.reshape(rows, groups, group_size)
    term0 = terms[0].reshape(rows, groups, group_size)
    term1 = terms[1].reshape(rows, groups, group_size)
    energy0 = energies[0].reshape(rows, groups, group_size)
    energy1 = energies[1].reshape(rows, groups, group_size)
    local = torch.arange(group_size, device=device, dtype=torch.long).view(1, 1, group_size).expand(rows, groups, group_size)
    plus_delta_by_code, minus_delta_by_code = _bf16_deltas_by_code(scales=scales_d, zeros=zeros_d)
    plus_delta_by_code = plus_delta_by_code.to(torch.float64)
    minus_delta_by_code = minus_delta_by_code.to(torch.float64)
    minus_delta = minus_delta_by_code.gather(-1, codes_g.clamp(0, 7))
    finite_minus = torch.isfinite(minus_delta)
    row_lower = torch.full((rows,), float("inf"), device=device, dtype=torch.float64)
    row_has_legal = torch.zeros((rows,), device=device, dtype=torch.bool)
    objectives = torch.zeros((), device=device, dtype=torch.long)
    endpoint_reductions = torch.zeros((), device=device, dtype=torch.long)
    for rho in RHO_GRID:
        recv_coeff = 1.0 + float(rho)
        supp_coeff = 1.0 + 1.0 / float(rho)
        for receiver_code in range(7):
            delta = plus_delta_by_code[..., receiver_code]
            valid_delta = torch.isfinite(delta) & (delta != 0.0)
            receiver_valid = (codes_g == receiver_code) & valid_delta.unsqueeze(-1)
            supplier_valid = (codes_g > 0) & finite_minus & valid_delta.unsqueeze(-1) & (minus_delta == -delta.unsqueeze(-1))
            d = delta.unsqueeze(-1)
            d2_half = d.square() * 0.5
            a0 = d * term0 + float(betas[0]) * d2_half * recv_coeff * energy0
            a1 = d * term1 + float(betas[1]) * d2_half * recv_coeff * energy1
            b0 = -d * term0 + float(betas[0]) * d2_half * supp_coeff * energy0
            b1 = -d * term1 + float(betas[1]) * d2_half * supp_coeff * energy1
            objective_results = (
                _objective_minima(
                    receiver_valid=receiver_valid,
                    supplier_valid=supplier_valid,
                    receiver_value=a0,
                    supplier_value=b0,
                    local=local,
                    group_size=group_size,
                ),
                _objective_minima(
                    receiver_valid=receiver_valid,
                    supplier_valid=supplier_valid,
                    receiver_value=a1,
                    supplier_value=b1,
                    local=local,
                    group_size=group_size,
                ),
                _objective_minima(
                    receiver_valid=receiver_valid,
                    supplier_valid=supplier_valid,
                    receiver_value=(a0 + a1) / 2.0,
                    supplier_value=(b0 + b1) / 2.0,
                    local=local,
                    group_size=group_size,
                ),
            )
            objective_valid = torch.stack([result["valid"] for result in objective_results], dim=-1)
            partition_valid = objective_valid.all(dim=-1)
            lower_bound = torch.stack([result["value"] for result in objective_results], dim=-1).amax(dim=-1)
            lower_bound = torch.where(partition_valid, lower_bound, torch.full_like(lower_bound, float("inf")))
            row_lower = torch.minimum(row_lower, lower_bound.min(dim=-1).values)
            row_has_legal |= partition_valid.any(dim=-1)
            objectives = objectives + objective_valid.sum()
            endpoint_reductions = endpoint_reductions + sum(result["endpoint_reductions"].sum() for result in objective_results)
    return _BoundRows(
        lower=row_lower,
        has_self_excluded_legal=row_has_legal,
        objectives=objectives,
        endpoint_reductions=endpoint_reductions,
    )


def _objective_minima(
    *,
    receiver_valid: torch.Tensor,
    supplier_valid: torch.Tensor,
    receiver_value: torch.Tensor,
    supplier_value: torch.Tensor,
    local: torch.Tensor,
    group_size: int,
) -> dict[str, torch.Tensor]:
    first_value, first_local = _masked_min_with_lowest_local(supplier_value, supplier_valid, local, group_size=group_size)
    second_value, second_local = _masked_min_with_lowest_local(
        supplier_value,
        supplier_valid & (local != first_local.unsqueeze(-1)),
        local,
        group_size=group_size,
    )
    use_first = local != first_local.unsqueeze(-1)
    selected_local = torch.where(use_first, first_local.unsqueeze(-1), second_local.unsqueeze(-1))
    selected_value = torch.where(use_first, first_value.unsqueeze(-1), second_value.unsqueeze(-1))
    valid = receiver_valid & (selected_local >= 0) & torch.isfinite(selected_value)
    value = receiver_value + selected_value
    best_value = _axis_min(value, valid, fill=float("inf"))
    any_valid = valid.any(dim=-1)
    return {
        "valid": any_valid,
        "value": best_value,
        "endpoint_reductions": valid.sum(dim=-1),
    }


def _masked_min_with_lowest_local(
    values: torch.Tensor,
    valid: torch.Tensor,
    local: torch.Tensor,
    *,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked = torch.where(valid, values, torch.full_like(values, float("inf")))
    best_value = masked.min(dim=-1).values
    best_local = torch.where(valid & (values == best_value.unsqueeze(-1)), local, torch.full_like(local, group_size)).min(dim=-1).values
    best_local = torch.where(torch.isfinite(best_value), best_local, torch.full_like(best_local, -1))
    return best_value, best_local


def _prepare_tensors(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        codes.to(device=device, dtype=torch.long),
        scales.to(device=device),
        zeros.to(device=device),
        fold_terms.to(device=device, dtype=torch.float64),
        fold_energies.to(device=device, dtype=torch.float64),
    )


def _prune_guard(lower: float, tau: float) -> float:
    return PRUNE_GUARD_ATOL + PRUNE_GUARD_RTOL * max(1.0, abs(float(lower)), abs(float(tau)))


def _rebase_root(root: GridYoungRootPair, *, module_name: str, row: int) -> GridYoungRootPair:
    return GridYoungRootPair(
        id=_legacy_transport_id(module_name, row, root.group, root.receiver_col, root.supplier_col),
        module=module_name,
        row=row,
        group=root.group,
        receiver_col=root.receiver_col,
        supplier_col=root.supplier_col,
        delta=root.delta,
        fold_linear=root.fold_linear,
        fold_quadratic_energy=root.fold_quadratic_energy,
        fold_penalty=root.fold_penalty,
        fold_majorized=root.fold_majorized,
        robust_cost=root.robust_cost,
        mean_cost=root.mean_cost,
        stable_pair_id=_stable_pair_id(module_name, row, root.group, root.delta, root.receiver_col, root.supplier_col),
        rho=root.rho,
        rho_index=root.rho_index,
    )


def _require_int(value: int, label: str) -> int:
    parsed = int(value)
    if parsed != value:
        raise ValueError(f"{label} must be an integer")
    return parsed
