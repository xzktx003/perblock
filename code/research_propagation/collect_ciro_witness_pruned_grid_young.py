"""CIRO-V5 witnessed lower-bound pruning for Grid-Young row roots.

This module is a streaming selector wrapper around the already reviewed V4
Grid-Young RMQ oracle.  The lower-bound path is intentionally conservative:
it computes row lower bounds and legal witnesses with bounded endpoint tensors,
uses actual legal witnesses only for pruning thresholds, and sends all unpruned
rows in a chunk through one dense-subset V4 exact call.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Mapping, Sequence

import torch

from research_propagation.certified_implicit_root_oracle import _legacy_transport_id, _stable_pair_id, json_sha256
from research_propagation.collect_ciro_curvature_rmq import _axis_min, _validate_curvature_inputs
from research_propagation.collect_ciro_full_root_streaming import (
    _bf16_deltas_by_code,
    _delta_lex_parts,
)
from research_propagation.collect_ciro_grid_young_rmq import (
    GROUP_SIZE,
    RHO_GRID,
    GridYoungRootPair,
    batched_grid_young_w3_g128_row_chunk_oracle_rmq,
)
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


PROTOCOL = "ciro_witness_pruned_grid_young_v1"
PRUNE_GUARD_ATOL = 1.0e-5
PRUNE_GUARD_RTOL = 1.0e-10
LOWER_BOUND_ALPHA_GRID = (1.0, 0.0, 0.5)


def _heap_key(root: GridYoungRootPair) -> tuple[float, float, str]:
    return (float(root.robust_cost), float(root.mean_cost), str(root.stable_pair_id))


@dataclass(frozen=True)
class _Retained:
    key: tuple[float, float, str]
    root: GridYoungRootPair

    def __lt__(self, other: "_Retained") -> bool:
        return self.key > other.key


@dataclass(frozen=True)
class _RowBound:
    row: int
    lower_bound: float
    witness: GridYoungRootPair | None
    partitions: int
    scalar_objectives: int
    endpoint_reductions: int
    has_legal_pair: bool


class WitnessPrunedGridYoungTopB:
    """Streaming V5 state with separate witness and exact heaps."""

    def __init__(self, *, budget: int):
        if int(budget) != budget or int(budget) <= 0:
            raise ValueError("budget must be a positive integer")
        self.budget = int(budget)
        self.capacity = self.budget + 1
        self._witness_heap: list[_Retained] = []
        self._exact_heap: list[_Retained] = []
        self._intervals_by_module: dict[str, list[tuple[int, int]]] = {}
        self._physical_to_module: dict[int, str] = {}
        self._module_to_physical: dict[str, int] = {}
        self._sealed_result: dict[str, Any] | None = None
        self.rows_total = 0
        self.rows_pruned = 0
        self.rows_exact = 0
        self.rows_no_legal_pair = 0
        self.total_chunks = 0
        self.lower_bound_partition_count = 0
        self.lower_bound_scalar_objectives = 0
        self.logical_endpoint_reductions = 0
        self.logical_exact_rmq_rows = 0
        self.logical_exact_rmq_tensor_sort_calls = 0
        self.logical_exact_rmq_queries = 0
        self.witness_heap_peak = 0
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
        """Validate, witness-scan, prune, and exact-route one row chunk."""

        if self._sealed_result is not None:
            raise ValueError("cannot add chunks after finalize")
        if not strict_safe:
            raise ValueError("V5 pruning requires strict_safe=True")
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

        row_bounds, bound_stats = _chunk_bounds_tensorized(
            module_name=module_name,
            row_start=row_start,
            codes=codes,
            scales=scales,
            zeros=zeros,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            strict_safe=strict_safe,
        )

        # All validation and bound computation above is side-effect free.  Only
        # now mutate streaming state.
        self._physical_to_module[physical_id] = module_name
        self._module_to_physical[module_name] = physical_id
        self._intervals_by_module.setdefault(module_name, []).append((row_start, row_stop))
        self.total_chunks += 1
        self.rows_total += rows
        self.lower_bound_partition_count += int(bound_stats["lower_bound_partition_count"])
        self.lower_bound_scalar_objectives += int(bound_stats["lower_bound_scalar_objectives"])
        self.logical_endpoint_reductions += int(bound_stats["logical_endpoint_reductions"])
        for bound in row_bounds:
            if bound.witness is not None:
                self._offer(self._witness_heap, bound.witness, heap_name="witness")

        witness_ready = len(self._witness_heap) == self.capacity
        tau = self._witness_heap[0].key[0] if witness_ready else float("inf")
        unpruned_local_rows: list[int] = []
        for local_row, bound in enumerate(row_bounds):
            if not bound.has_legal_pair:
                self.rows_no_legal_pair += 1
                continue
            if witness_ready:
                lower = float(bound.lower_bound)
                tau_value = float(tau)
                if not math.isfinite(lower) or not math.isfinite(tau_value):
                    raise ValueError("prune lower bound and tau must be finite")
                guard = _prune_guard(lower, tau_value)
                margin = lower - tau_value
                adjusted_margin = margin - guard
                if not math.isfinite(guard) or not math.isfinite(margin) or not math.isfinite(adjusted_margin):
                    raise ValueError("prune guard and margins must be finite")
                if adjusted_margin > 0.0:
                    # The mathematical certificate is strict ``L > tau``; the
                    # implementation uses a conservative numerical guard before
                    # pruning because V4 exact replay materializes float32
                    # roots while this lower-bound path is evaluated in f64.
                    self.rows_pruned += 1
                    self.min_pruned_margin = margin if self.min_pruned_margin is None else min(self.min_pruned_margin, margin)
                    self.min_guard_adjusted_pruned_margin = (
                        adjusted_margin
                        if self.min_guard_adjusted_pruned_margin is None
                        else min(self.min_guard_adjusted_pruned_margin, adjusted_margin)
                    )
                    self.min_prune_tau = tau_value if self.min_prune_tau is None else min(self.min_prune_tau, tau_value)
                    self.max_prune_tau = tau_value if self.max_prune_tau is None else max(self.max_prune_tau, tau_value)
                    continue
                if margin > 0.0:
                    # Close numerical calls are intentionally exact-replayed.
                    pass
            elif not math.isfinite(float(bound.lower_bound)):
                raise ValueError("legal row lower bound must be finite")
            unpruned_local_rows.append(local_row)
        if unpruned_local_rows:
            subset_codes = torch.as_tensor(unpruned_local_rows, dtype=torch.long, device=codes.device)
            subset_terms = torch.as_tensor(unpruned_local_rows, dtype=torch.long, device=fold_terms.device)
            self.rows_exact += len(unpruned_local_rows)
            self.logical_exact_rmq_rows += len(unpruned_local_rows)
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
            self.logical_exact_rmq_tensor_sort_calls += int(exact["stats"].get("tensor_sort_calls", 0))
            self.logical_exact_rmq_queries += int(exact["stats"].get("queries", 0))
            row_map = {dense_row: row_start + local_row for dense_row, local_row in enumerate(unpruned_local_rows)}
            for root in exact["row_roots"]:
                self._offer(self._exact_heap, _rebase_root(root, module_name=module_name, row=row_map[root.row]), heap_name="exact")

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
            "rows_pruned": self.rows_pruned,
            "rows_exact": self.rows_exact,
            "rows_no_legal_pair": self.rows_no_legal_pair,
            "total_chunks": self.total_chunks,
            "lower_bound_partition_count": self.lower_bound_partition_count,
            "lower_bound_scalar_objectives": self.lower_bound_scalar_objectives,
            "logical_endpoint_reductions": self.logical_endpoint_reductions,
            "witness_heap_peak": self.witness_heap_peak,
            "exact_heap_peak": self.exact_heap_peak,
            "max_persistent_root_records": self.witness_heap_peak + self.exact_heap_peak,
            "persistent_root_record_bound": 2 * self.capacity,
            "logical_exact_rmq_rows": self.logical_exact_rmq_rows,
            "logical_exact_rmq_tensor_sort_calls": self.logical_exact_rmq_tensor_sort_calls,
            "logical_exact_rmq_queries": self.logical_exact_rmq_queries,
            "physical_modules_seen": len(self._physical_to_module),
            "logical_modules_seen": len(self._module_to_physical),
            "materialized_pairs": 0,
            "materialized_pair_tensors": 0,
            "materialized_models": 0,
            "materialized_pairs0": True,
            "strict_prune_only": True,
            "lower_bound_alpha_grid": list(LOWER_BOUND_ALPHA_GRID),
            "lower_bound_scalarization": "A3_q0_q1_mean",
            "prune_guard_atol": PRUNE_GUARD_ATOL,
            "prune_guard_rtol": PRUNE_GUARD_RTOL,
            "min_pruned_margin": self.min_pruned_margin,
            "min_guard_adjusted_pruned_margin": self.min_guard_adjusted_pruned_margin,
            "min_prune_tau": self.min_prune_tau,
            "max_prune_tau": self.max_prune_tau,
            "threshold_B": list(threshold_b),
            "threshold_B_plus_1": list(threshold_b_plus_1),
            "selected_ids_sha256": json_sha256(selected_ids),
            "exact_top_b_claimed": True,
            "exact_top_b_reason": "witness_pruned_equivalent_to_full_grid_young",
            "local_curvature_surrogate_only": True,
            "transformer_nll_certificate": False,
        }
        self._sealed_result = {
            "protocol": PROTOCOL,
            "selected": selected,
            "selected_ids": selected_ids,
            "receipt": receipt,
            "certificate": {
                "proof_version": "v5_witness_lower_bound_pruning_v1",
                "threshold_B": list(threshold_b),
                "threshold_B_plus_1": list(threshold_b_plus_1),
                "exact_top_b_claimed": True,
                "pruned_rows_lower_bound_strictly_above_witness_tau": self.rows_pruned > 0,
                "strict_prune_only": True,
                "lower_bound_alpha_grid": list(LOWER_BOUND_ALPHA_GRID),
                "lower_bound_scalarization": "A3_q0_q1_mean",
                "prune_guard_atol": PRUNE_GUARD_ATOL,
                "prune_guard_rtol": PRUNE_GUARD_RTOL,
                "pruned_count": self.rows_pruned,
                "min_pruned_margin": self.min_pruned_margin,
                "min_guard_adjusted_pruned_margin": self.min_guard_adjusted_pruned_margin,
                "min_prune_tau": self.min_prune_tau,
                "max_prune_tau": self.max_prune_tau,
                "exact_unpruned_rows_replayed_by_v4": True,
                "transformer_nll_certificate": False,
            },
        }
        return self._sealed_result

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

    def _offer(self, heap: list[_Retained], root: GridYoungRootPair, *, heap_name: str) -> None:
        item = _Retained(_heap_key(root), root)
        if len(heap) < self.capacity:
            heapq.heappush(heap, item)
        elif item.key < heap[0].key:
            heapq.heapreplace(heap, item)
        if heap_name == "witness":
            self.witness_heap_peak = max(self.witness_heap_peak, len(heap))
        else:
            self.exact_heap_peak = max(self.exact_heap_peak, len(heap))


def witness_pruned_grid_young_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    budget: int,
) -> dict[str, Any]:
    state = WitnessPrunedGridYoungTopB(budget=budget)
    for chunk in chunks:
        state.add_chunk(**chunk)
    return state.finalize()


def _chunk_bounds_tensorized(
    *,
    module_name: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    strict_safe: bool,
) -> tuple[list[_RowBound], dict[str, int]]:
    """Return row lower bounds/witnesses with bounded endpoint tensors.

    This is the production lower-bound path.  It loops only over the fixed
    protocol grids (7 receiver codes, 3 rho values, 3 scalar objectives) and
    reduces whole row chunks at once.  Each objective uses two masked ``min``
    reductions to get top-2 suppliers with lowest local-index tie break, so a
    receiver can exclude itself without a Python supplier sort.
    """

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
    codes_d = codes.to(device=device, dtype=torch.long)
    scales_d = scales.to(device=device)
    zeros_d = zeros.to(device=device)
    terms = fold_terms.to(device=device, dtype=torch.float64)
    energies = fold_energies.to(device=device, dtype=torch.float64)
    codes_g = codes_d.reshape(rows, groups, group_size)
    term0 = terms[0].reshape(rows, groups, group_size)
    term1 = terms[1].reshape(rows, groups, group_size)
    energy0 = energies[0].reshape(rows, groups, group_size)
    energy1 = energies[1].reshape(rows, groups, group_size)
    plus_delta_by_code, minus_delta_by_code = _bf16_deltas_by_code(scales=scales_d, zeros=zeros_d)
    plus_delta_by_code = plus_delta_by_code.to(torch.float64)
    minus_delta_by_code = minus_delta_by_code.to(torch.float64)
    minus_delta = minus_delta_by_code.gather(-1, codes_g.clamp(0, 7))
    finite_minus = torch.isfinite(minus_delta)
    local = torch.arange(group_size, device=device, dtype=torch.long).view(1, 1, group_size).expand(rows, groups, group_size)
    group_index = torch.arange(groups, device=device, dtype=torch.long).view(1, groups).expand(rows, groups)

    row_lower = torch.full((rows,), float("inf"), device=device)
    partitions_per_row = torch.zeros((rows,), dtype=torch.long, device=device)
    scalar_objectives_per_row = torch.zeros((rows,), dtype=torch.long, device=device)
    endpoint_reductions_per_row = torch.zeros((rows,), dtype=torch.long, device=device)
    witness = _empty_witness(rows=rows, groups=groups, group_size=group_size, device=device)

    for rho_index, rho in enumerate(RHO_GRID):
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
            objective_results = [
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
            ]
            objective_valid = torch.stack([result["valid"] for result in objective_results], dim=-1)
            partition_valid = objective_valid.all(dim=-1)
            lower_bound = torch.stack([result["value"] for result in objective_results], dim=-1).amax(dim=-1)
            lower_bound = torch.where(partition_valid, lower_bound, torch.full_like(lower_bound, float("inf")))
            row_partition_lower = lower_bound.min(dim=-1).values
            row_lower = torch.minimum(row_lower, row_partition_lower)
            partitions_per_row += partition_valid.sum(dim=-1)
            scalar_objectives_per_row += objective_valid.sum(dim=(1, 2))
            endpoint_reductions_per_row += sum(result["endpoint_reductions"].sum(dim=-1) for result in objective_results)
            for result in objective_results:
                metrics = _pair_metrics_from_indices(
                    receiver_local=result["receiver"],
                    supplier_local=result["supplier"],
                    delta=delta,
                    term0=term0,
                    term1=term1,
                    energy0=energy0,
                    energy1=energy1,
                    betas=betas,
                    rho=float(rho),
                    rho_index=rho_index,
                    group_index=group_index,
                    group_size=group_size,
                    strict_safe=strict_safe,
                )
                witness = _merge_witness(witness, metrics)

    packed_names = (
        "row_lower",
        "partitions",
        "scalar_objectives",
        "endpoint_reductions",
        "witness_robust",
        "witness_group",
        "witness_receiver",
        "witness_supplier",
        "witness_rho_index",
        "witness_rho",
        "witness_linear0",
        "witness_linear1",
        "witness_quadratic0",
        "witness_quadratic1",
        "witness_delta",
    )
    packed = torch.stack(
        [
            row_lower.double(),
            partitions_per_row.double(),
            scalar_objectives_per_row.double(),
            endpoint_reductions_per_row.double(),
            witness["robust"].double(),
            witness["group"].double(),
            witness["receiver"].double(),
            witness["supplier"].double(),
            witness["rho_index"].double(),
            witness["rho"].double(),
            witness["linear0"].double(),
            witness["linear1"].double(),
            witness["quadratic0"].double(),
            witness["quadratic1"].double(),
            witness["delta"].double(),
        ],
        dim=1,
    ).detach().cpu()
    materialized = {name: packed[:, index] for index, name in enumerate(packed_names)}
    row_bounds: list[_RowBound] = []
    for local_row in range(rows):
        partition_count = int(materialized["partitions"][local_row])
        lower_value = float(materialized["row_lower"][local_row])
        if partition_count > 0 and not math.isfinite(lower_value):
            raise ValueError("legal row lower bound must be finite")
        witness_root = _materialize_witness(
            materialized=materialized,
            module_name=module_name,
            row=row_start + local_row,
            local_row=local_row,
            betas=betas,
        )
        has_legal = partition_count > 0
        row_bounds.append(
            _RowBound(
                row=row_start + local_row,
                lower_bound=lower_value,
                witness=witness_root,
                partitions=partition_count,
                scalar_objectives=int(materialized["scalar_objectives"][local_row]),
                endpoint_reductions=int(materialized["endpoint_reductions"][local_row]),
                has_legal_pair=has_legal,
            )
        )
    stats = {
        "lower_bound_partition_count": sum(bound.partitions for bound in row_bounds),
        "lower_bound_scalar_objectives": sum(bound.scalar_objectives for bound in row_bounds),
        "logical_endpoint_reductions": sum(bound.endpoint_reductions for bound in row_bounds),
    }
    return row_bounds, stats


def _prune_guard(lower: float, tau: float) -> float:
    return PRUNE_GUARD_ATOL + PRUNE_GUARD_RTOL * max(1.0, abs(float(lower)), abs(float(tau)))


def _empty_witness(*, rows: int, groups: int, group_size: int, device: torch.device) -> dict[str, torch.Tensor]:
    shape = (rows,)
    return {
        "robust": torch.full(shape, float("inf"), device=device),
        "mean": torch.full(shape, float("inf"), device=device),
        "group": torch.full(shape, groups, dtype=torch.long, device=device),
        "delta_sign": torch.full(shape, 2, dtype=torch.long, device=device),
        "delta_low_bits": torch.full(shape, 0x7FFFFFFFFFFFFFFF, dtype=torch.long, device=device),
        "receiver": torch.full(shape, group_size, dtype=torch.long, device=device),
        "supplier": torch.full(shape, group_size, dtype=torch.long, device=device),
        "rho_index": torch.full(shape, len(RHO_GRID), dtype=torch.long, device=device),
        "rho": torch.zeros(shape, dtype=torch.float64, device=device),
        "linear0": torch.zeros(shape, dtype=torch.float64, device=device),
        "linear1": torch.zeros(shape, dtype=torch.float64, device=device),
        "quadratic0": torch.zeros(shape, dtype=torch.float64, device=device),
        "quadratic1": torch.zeros(shape, dtype=torch.float64, device=device),
        "penalty0": torch.zeros(shape, dtype=torch.float64, device=device),
        "penalty1": torch.zeros(shape, dtype=torch.float64, device=device),
        "major0": torch.zeros(shape, dtype=torch.float64, device=device),
        "major1": torch.zeros(shape, dtype=torch.float64, device=device),
        "delta": torch.zeros(shape, dtype=torch.float64, device=device),
    }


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
    best_receiver = _axis_min(local, valid & (value == best_value.unsqueeze(-1)), fill=group_size)
    any_valid = valid.any(dim=-1)
    safe_receiver = best_receiver.clamp(0, group_size - 1).unsqueeze(-1)
    best_supplier = selected_local.gather(-1, safe_receiver).squeeze(-1)
    best_receiver = torch.where(any_valid, best_receiver, torch.full_like(best_receiver, group_size))
    best_supplier = torch.where(any_valid, best_supplier, torch.full_like(best_supplier, group_size))
    return {
        "valid": any_valid,
        "value": best_value,
        "receiver": best_receiver,
        "supplier": best_supplier,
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


def _pair_metrics_from_indices(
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
    rho_index: int,
    group_index: torch.Tensor,
    group_size: int,
    strict_safe: bool,
) -> dict[str, torch.Tensor]:
    d = delta
    d2_half = d.square() * 0.5
    valid = (receiver_local < group_size) & (supplier_local >= 0) & (supplier_local < group_size) & (supplier_local != receiver_local)
    recv_t0 = _safe_gather_float(term0, receiver_local, group_size=group_size)
    recv_t1 = _safe_gather_float(term1, receiver_local, group_size=group_size)
    supp_t0 = _safe_gather_float(term0, supplier_local, group_size=group_size)
    supp_t1 = _safe_gather_float(term1, supplier_local, group_size=group_size)
    recv_e0 = _safe_gather_float(energy0, receiver_local, group_size=group_size)
    recv_e1 = _safe_gather_float(energy1, receiver_local, group_size=group_size)
    supp_e0 = _safe_gather_float(energy0, supplier_local, group_size=group_size)
    supp_e1 = _safe_gather_float(energy1, supplier_local, group_size=group_size)
    linear0 = d * (recv_t0 - supp_t0)
    linear1 = d * (recv_t1 - supp_t1)
    quadratic0 = d2_half * ((1.0 + float(rho)) * recv_e0 + (1.0 + 1.0 / float(rho)) * supp_e0)
    quadratic1 = d2_half * ((1.0 + float(rho)) * recv_e1 + (1.0 + 1.0 / float(rho)) * supp_e1)
    penalty0 = float(betas[0]) * quadratic0
    penalty1 = float(betas[1]) * quadratic1
    major0 = linear0 + penalty0
    major1 = linear1 + penalty1
    robust = torch.maximum(major0, major1)
    mean = (major0 + major1) / 2.0
    delta_sign, delta_low_bits = _delta_lex_parts(d)
    valid = valid & torch.isfinite(major0) & torch.isfinite(major1)
    if strict_safe:
        valid = valid & (major0 < 0.0) & (major1 < 0.0)
    reduced = _reduce_group_witness(
        valid=valid,
        robust=robust,
        mean=mean,
        group=group_index,
        delta_sign=delta_sign,
        delta_low_bits=delta_low_bits,
        receiver=receiver_local,
        supplier=supplier_local,
        group_size=group_size,
    )
    values = {
        "linear0": linear0,
        "linear1": linear1,
        "quadratic0": quadratic0,
        "quadratic1": quadratic1,
        "penalty0": penalty0,
        "penalty1": penalty1,
        "major0": major0,
        "major1": major1,
        "delta": d,
    }
    for key, tensor in values.items():
        reduced[key] = _axis_min(tensor, reduced["mask"], fill=float("inf"))
        reduced[key] = torch.where(reduced["valid"], reduced[key], torch.zeros_like(reduced[key]))
    reduced["rho"] = torch.full_like(reduced["robust"], float(rho))
    reduced["rho_index"] = torch.full_like(reduced["group"], int(rho_index))
    return reduced


def _safe_gather_float(values: torch.Tensor, local: torch.Tensor, *, group_size: int) -> torch.Tensor:
    safe = local.clamp(0, group_size - 1)
    gathered = values.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
    return torch.where((local >= 0) & (local < group_size), gathered, torch.full_like(gathered, float("nan")))


def _reduce_group_witness(
    *,
    valid: torch.Tensor,
    robust: torch.Tensor,
    mean: torch.Tensor,
    group: torch.Tensor,
    delta_sign: torch.Tensor,
    delta_low_bits: torch.Tensor,
    receiver: torch.Tensor,
    supplier: torch.Tensor,
    group_size: int,
) -> dict[str, torch.Tensor]:
    best_robust = _axis_min(robust, valid, fill=float("inf"))
    mask = valid & (robust == best_robust.unsqueeze(-1))
    best_mean = _axis_min(mean, mask, fill=float("inf"))
    mask = mask & (mean == best_mean.unsqueeze(-1))
    best_group = _axis_min(group, mask, fill=group.shape[-1])
    mask = mask & (group == best_group.unsqueeze(-1))
    best_delta_sign = _axis_min(delta_sign, mask, fill=2)
    mask = mask & (delta_sign == best_delta_sign.unsqueeze(-1))
    best_delta_low_bits = _axis_min(delta_low_bits, mask, fill=0x7FFFFFFFFFFFFFFF)
    mask = mask & (delta_low_bits == best_delta_low_bits.unsqueeze(-1))
    best_receiver = _axis_min(receiver, mask, fill=group_size)
    mask = mask & (receiver == best_receiver.unsqueeze(-1))
    best_supplier = _axis_min(supplier, mask, fill=group_size)
    mask = mask & (supplier == best_supplier.unsqueeze(-1))
    any_valid = valid.any(dim=-1)
    return {
        "valid": any_valid,
        "mask": mask,
        "robust": best_robust,
        "mean": best_mean,
        "group": best_group,
        "delta_sign": best_delta_sign,
        "delta_low_bits": best_delta_low_bits,
        "receiver": best_receiver,
        "supplier": best_supplier,
    }


def _merge_witness(current: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    better = candidate["valid"] & (
        (candidate["robust"] < current["robust"])
        | ((candidate["robust"] == current["robust"]) & (candidate["mean"] < current["mean"]))
        | ((candidate["robust"] == current["robust"]) & (candidate["mean"] == current["mean"]) & (candidate["group"] < current["group"]))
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
    return {key: torch.where(better, candidate[key], value) for key, value in current.items()}


def _materialize_witness(
    *,
    materialized: Mapping[str, torch.Tensor],
    module_name: str,
    row: int,
    local_row: int,
    betas: tuple[float, float],
) -> GridYoungRootPair | None:
    robust = float(materialized["witness_robust"][local_row])
    if not math.isfinite(robust):
        return None
    group = int(materialized["witness_group"][local_row])
    recv_local = int(materialized["witness_receiver"][local_row])
    supp_local = int(materialized["witness_supplier"][local_row])
    receiver_col = group * GROUP_SIZE + recv_local
    supplier_col = group * GROUP_SIZE + supp_local
    delta = float(materialized["witness_delta"][local_row])
    linear = (float(materialized["witness_linear0"][local_row]), float(materialized["witness_linear1"][local_row]))
    quadratic = (
        float(materialized["witness_quadratic0"][local_row]),
        float(materialized["witness_quadratic1"][local_row]),
    )
    penalty = (float(betas[0]) * quadratic[0], float(betas[1]) * quadratic[1])
    majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
    return GridYoungRootPair(
        id=_legacy_transport_id(module_name, row, group, receiver_col, supplier_col),
        module=module_name,
        row=row,
        group=group,
        receiver_col=receiver_col,
        supplier_col=supplier_col,
        delta=delta,
        fold_linear=linear,
        fold_quadratic_energy=quadratic,
        fold_penalty=penalty,
        fold_majorized=majorized,
        robust_cost=max(majorized),
        mean_cost=sum(majorized) / 2.0,
        stable_pair_id=_stable_pair_id(module_name, row, group, delta, receiver_col, supplier_col),
        rho=float(materialized["witness_rho"][local_row]),
        rho_index=int(materialized["witness_rho_index"][local_row]),
    )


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


def _row_bound(
    *,
    module_name: str,
    row: int,
    local_row: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    strict_safe: bool,
) -> _RowBound:
    in_features = int(codes.shape[1])
    groups = in_features // GROUP_SIZE
    best_lower = float("inf")
    best_witness: GridYoungRootPair | None = None
    partitions = 0
    pair_evaluations = 0
    for group in range(groups):
        start = group * GROUP_SIZE
        stop = start + GROUP_SIZE
        group_codes = [int(value) for value in codes[local_row, start:stop].tolist()]
        for receiver_code in range(7):
            receiver_delta = _receiver_delta_for_code(
                code=receiver_code,
                codes=group_codes,
                scale=scales[local_row, group],
                zero=zeros[local_row, group],
            )
            if receiver_delta is None:
                continue
            for rho_index, rho in enumerate(RHO_GRID):
                partition = _partition_bound(
                    module_name=module_name,
                    row=row,
                    group=group,
                    group_start_col=start,
                    receiver_code=receiver_code,
                    delta=receiver_delta,
                    scale=scales[local_row, group],
                    zero=zeros[local_row, group],
                    codes=group_codes,
                    fold_terms=fold_terms[:, local_row, start:stop],
                    fold_energies=fold_energies[:, local_row, start:stop],
                    betas=betas,
                    rho=float(rho),
                    rho_index=rho_index,
                    strict_safe=strict_safe,
                )
                if partition is None:
                    continue
                partitions += 1
                pair_evaluations += partition["pair_evaluations"]
                best_lower = min(best_lower, float(partition["lower_bound"]))
                witness = partition["witness"]
                if witness is not None and (best_witness is None or witness.lex_key() < best_witness.lex_key()):
                    best_witness = witness
    return _RowBound(
        row=row,
        lower_bound=best_lower,
        witness=best_witness,
        partitions=partitions,
        scalar_objectives=3 * partitions,
        endpoint_reductions=pair_evaluations,
        has_legal_pair=partitions > 0 and math.isfinite(best_lower),
    )


def _partition_bound(
    *,
    module_name: str,
    row: int,
    group: int,
    group_start_col: int,
    receiver_code: int,
    delta: float,
    scale: Any,
    zero: Any,
    codes: Sequence[int],
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    rho: float,
    rho_index: int,
    strict_safe: bool,
) -> dict[str, Any] | None:
    minima: dict[str, tuple[float, GridYoungRootPair] | None] = {"q0": None, "q1": None, "mean": None}
    receivers = [local for local, code in enumerate(codes) if code == receiver_code]
    suppliers = []
    for supplier_local, supplier_code in enumerate(codes):
        if supplier_code <= 0:
            continue
        supplier_delta = bf16_code_delta(scale, zero, supplier_code, -1)
        if math.isfinite(supplier_delta) and supplier_delta == -delta:
            suppliers.append((supplier_local, supplier_code))
    if not receivers or not suppliers:
        return None
    receiver_queries = 0
    for objective in ("q0", "q1", "mean"):
        best_suppliers = _top2_suppliers_for_objective(
            suppliers=suppliers,
            delta=delta,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            rho=rho,
            objective=objective,
        )
        if not best_suppliers:
            continue
        for receiver_local in receivers:
            supplier = _select_supplier_not_self(best_suppliers, receiver_local)
            if supplier is None:
                continue
            supplier_local, supplier_code = supplier
            pair = _root_from_pair(
                module_name=module_name,
                row=row,
                group=group,
                group_start_col=group_start_col,
                receiver_local=receiver_local,
                supplier_local=supplier_local,
                receiver_code=receiver_code,
                supplier_code=supplier_code,
                delta=delta,
                fold_terms=fold_terms,
                fold_energies=fold_energies,
                betas=betas,
                rho=rho,
                rho_index=rho_index,
                strict_safe=False,
            )
            if pair is None:
                continue
            receiver_queries += 1
            if objective == "q0":
                _maybe_update_minima(minima, objective, pair.fold_majorized[0], pair)
            elif objective == "q1":
                _maybe_update_minima(minima, objective, pair.fold_majorized[1], pair)
            else:
                _maybe_update_minima(minima, objective, pair.mean_cost, pair)
    present = [item for item in minima.values() if item is not None]
    if not present:
        return None
    lower_bound = max(float(item[0]) for item in present)
    witness: GridYoungRootPair | None = None
    for _value, pair in present:
        if (not strict_safe) or (pair.fold_majorized[0] < 0.0 and pair.fold_majorized[1] < 0.0):
            if witness is None or pair.lex_key() < witness.lex_key():
                witness = pair
    return {"lower_bound": lower_bound, "witness": witness, "pair_evaluations": receiver_queries}


def _top2_suppliers_for_objective(
    *,
    suppliers: Sequence[tuple[int, int]],
    delta: float,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    rho: float,
    objective: str,
) -> list[tuple[int, int]]:
    best: list[tuple[float, int, int]] = []
    for supplier_local, supplier_code in suppliers:
        b0, b1 = _supplier_b_values(
            supplier_local=supplier_local,
            delta=delta,
            fold_terms=fold_terms,
            fold_energies=fold_energies,
            betas=betas,
            rho=rho,
        )
        if objective == "q0":
            value = b0
        elif objective == "q1":
            value = b1
        else:
            value = (b0 + b1) / 2.0
        candidate = (float(value), supplier_local, supplier_code)
        if len(best) < 2:
            best.append(candidate)
            if len(best) == 2 and (best[1][0], best[1][1]) < (best[0][0], best[0][1]):
                best[0], best[1] = best[1], best[0]
        elif (candidate[0], candidate[1]) < (best[0][0], best[0][1]):
            best[1] = best[0]
            best[0] = candidate
        elif (candidate[0], candidate[1]) < (best[1][0], best[1][1]):
            best[1] = candidate
    return [(supplier_local, supplier_code) for _value, supplier_local, supplier_code in best]


def _supplier_b_values(
    *,
    supplier_local: int,
    delta: float,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    rho: float,
) -> tuple[float, float]:
    d2_half = float(delta) * float(delta) * 0.5
    coeff = 1.0 + 1.0 / float(rho)
    return (
        -float(delta) * float(fold_terms[0, supplier_local])
        + float(betas[0]) * d2_half * coeff * float(fold_energies[0, supplier_local]),
        -float(delta) * float(fold_terms[1, supplier_local])
        + float(betas[1]) * d2_half * coeff * float(fold_energies[1, supplier_local]),
    )


def _select_supplier_not_self(
    suppliers: Sequence[tuple[int, int]],
    receiver_local: int,
) -> tuple[int, int] | None:
    for supplier in suppliers:
        if supplier[0] != receiver_local:
            return supplier
    return None


def _root_from_pair(
    *,
    module_name: str,
    row: int,
    group: int,
    group_start_col: int,
    receiver_local: int,
    supplier_local: int,
    receiver_code: int,
    supplier_code: int,
    delta: float,
    fold_terms: torch.Tensor,
    fold_energies: torch.Tensor,
    betas: tuple[float, float],
    rho: float,
    rho_index: int,
    strict_safe: bool,
) -> GridYoungRootPair | None:
    if receiver_code >= 7 or supplier_code <= 0:
        return None
    receiver_col = group_start_col + receiver_local
    supplier_col = group_start_col + supplier_local
    linear = (
        float(delta) * (float(fold_terms[0, receiver_local]) - float(fold_terms[0, supplier_local])),
        float(delta) * (float(fold_terms[1, receiver_local]) - float(fold_terms[1, supplier_local])),
    )
    d2_half = float(delta) * float(delta) * 0.5
    quadratic = (
        d2_half
        * (
            (1.0 + float(rho)) * float(fold_energies[0, receiver_local])
            + (1.0 + 1.0 / float(rho)) * float(fold_energies[0, supplier_local])
        ),
        d2_half
        * (
            (1.0 + float(rho)) * float(fold_energies[1, receiver_local])
            + (1.0 + 1.0 / float(rho)) * float(fold_energies[1, supplier_local])
        ),
    )
    penalty = (float(betas[0]) * quadratic[0], float(betas[1]) * quadratic[1])
    majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
    if strict_safe and not (majorized[0] < 0.0 and majorized[1] < 0.0):
        return None
    return GridYoungRootPair(
        id=_legacy_transport_id(module_name, row, group, receiver_col, supplier_col),
        module=module_name,
        row=row,
        group=group,
        receiver_col=receiver_col,
        supplier_col=supplier_col,
        delta=float(delta),
        fold_linear=linear,
        fold_quadratic_energy=quadratic,
        fold_penalty=penalty,
        fold_majorized=majorized,
        robust_cost=max(majorized),
        mean_cost=sum(majorized) / 2.0,
        stable_pair_id=_stable_pair_id(module_name, row, group, float(delta), receiver_col, supplier_col),
        rho=float(rho),
        rho_index=int(rho_index),
    )


def _receiver_delta_for_code(
    *,
    code: int,
    codes: Sequence[int],
    scale: Any,
    zero: Any,
) -> float | None:
    if code >= 7 or code not in codes:
        return None
    delta = bf16_code_delta(scale, zero, code, 1)
    if not math.isfinite(delta) or delta == 0.0:
        return None
    return float(delta)


def _maybe_update_minima(
    minima: dict[str, tuple[float, GridYoungRootPair] | None],
    key: str,
    value: float,
    root: GridYoungRootPair,
) -> None:
    old = minima[key]
    candidate = (float(value), root)
    if old is None or (candidate[0], root.stable_pair_id, root.rho_index) < (old[0], old[1].stable_pair_id, old[1].rho_index):
        minima[key] = candidate


def _require_int(value: int, label: str) -> int:
    parsed = int(value)
    if parsed != value:
        raise ValueError(f"{label} must be an integer")
    return parsed
