"""A1-only exact replay variant for CIRO exact-heap screening.

This variant intentionally keeps the V7 exact ``B+1`` heap certificate and
the same strict lower-bound pruning rule, but removes the A3/tight stage.  Once
the heap is warm, a row is either pruned by the cheap A1 lower bound or replayed
exactly by the V4 Grid-Young row oracle.  It is therefore a diagnostic research
variant for isolating how much of the cascade's benefit comes from the first
cheap certificate alone.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from research_propagation.certified_implicit_root_oracle import json_sha256
from research_propagation.collect_ciro_curvature_rmq import _validate_curvature_inputs
from research_propagation.collect_ciro_exact_heap_certificate_cascade import (
    CHEAP_ALPHA_GRID,
    ExactHeapCertificateCascadeTopB,
    GROUP_SIZE,
    PRUNE_GUARD_ATOL,
    PRUNE_GUARD_RTOL,
    _cheap_a1_bounds_tensorized,
    _heap_key,
    _pack_bound_rows_for_host,
    _require_int,
)


PROTOCOL = "ciro_a1_only_exact_replay_v1"


class A1OnlyExactReplayTopB(ExactHeapCertificateCascadeTopB):
    """Exact top-B selector using only A1 pruning plus V4 exact replay.

    The class deliberately reuses the parent exact heap, row/module conflict
    checks, strict prune guard, exact replay path, and underfill/finalization
    certificate.  The only algorithmic difference is that A3 is never evaluated:
    every A1 survivor is sent directly to exact replay.
    """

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
        """Route one row chunk through warm-start, A1 prune, and exact replay."""

        if self._sealed_result is not None:
            raise ValueError("cannot add chunks after finalize")
        if not strict_safe:
            raise ValueError("A1-only exact replay requires strict_safe=True")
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

        exact_local_rows: list[int] = []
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
                exact_local_rows.append(local_row)
        self.cheap_survivor_rows += len(exact_local_rows)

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
        """Return an exact-top-B certificate that explicitly names A1-only use."""

        if self._sealed_result is not None and self._sealed_result.get("protocol") == PROTOCOL:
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
            "method": "a1_only_exact_replay",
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
            "a1_survivor_exact_rows": self.stage3_exact_rows,
            "a1_survivor_exact_chunks": self.stage3_exact_chunks,
            "stage3_exact_rows": self.stage3_exact_rows,
            "stage3_exact_chunks": self.stage3_exact_chunks,
            "cheap_evaluated_rows": self.cheap_evaluated_rows,
            "cheap_pruned_rows": self.cheap_pruned_rows,
            "cheap_survivor_rows": self.cheap_survivor_rows,
            "cheap_scalar_objectives": self.cheap_scalar_objectives,
            "cheap_endpoint_reductions": self.cheap_endpoint_reductions,
            "cheap_alpha_grid": list(CHEAP_ALPHA_GRID),
            "cheap_bound": "A1_alpha_0p5_mean_linear_no_penalty",
            "tight_evaluated_rows": 0,
            "tight_pruned_rows": 0,
            "tight_survivor_rows": 0,
            "tight_scalar_objectives": 0,
            "tight_endpoint_reductions": 0,
            "tight_alpha_grid": [],
            "tight_rho_grid": [],
            "tight_bound": "not_used_a1_only",
            "a3_used": False,
            "a3_tight_rows": 0,
            "a3_endpoint_reductions": 0,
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
            "exact_top_b_reason": "a1_lower_bound_pruned_rows_strictly_above_exact_heap_tau_else_exact_v4_replay",
        }
        self._sealed_result = {
            "protocol": PROTOCOL,
            "selected": selected,
            "selected_ids": selected_ids,
            "receipt": receipt,
            "certificate": {
                "proof_version": "a1_only_exact_replay_v1",
                "threshold_B": list(threshold_b),
                "threshold_B_plus_1": list(threshold_b_plus_1),
                "exact_top_b_claimed": True,
                "strict_prune_only": True,
                "tau_source": "single_exact_heap_B_plus_1",
                "cheap_bound": "A1_alpha_0p5_mean_linear_no_penalty",
                "tight_bound": "not_used_a1_only",
                "a3_used": False,
                "a3_tight_rows": 0,
                "a3_endpoint_reductions": 0,
                "pruned_count": self.rows_pruned,
                "min_pruned_margin": self.min_pruned_margin,
                "min_guard_adjusted_pruned_margin": self.min_guard_adjusted_pruned_margin,
                "exact_unpruned_rows_replayed_by_v4": True,
                "transformer_nll_certificate": False,
            },
        }
        return self._sealed_result


def a1_only_exact_replay_from_chunks(chunks: list[dict[str, Any]], *, budget: int) -> dict[str, Any]:
    state = A1OnlyExactReplayTopB(budget=budget)
    for chunk in chunks:
        state.add_chunk(**chunk)
    return state.finalize()
