"""Exact streaming top-B selector for curvature-damped row roots.

The selector consumes row-root chunks in collector order and keeps only the
best ``B+1`` roots by curvature lexicographic key.  It deliberately assumes a
pure row-partitioned problem: chunks must be non-overlapping within each module
and roots must not carry cross-row conflict keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Mapping, Sequence

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.certified_implicit_root_oracle import json_sha256


PROTOCOL = "streaming_curvature_topb_v1"


def _lex_key(root: CurvatureRootPair) -> tuple[float, float, str]:
    return (float(root.robust_cost), float(root.mean_cost), str(root.stable_pair_id))


@dataclass(frozen=True)
class _RetainedRoot:
    key: tuple[float, float, str]
    root: CurvatureRootPair

    def __lt__(self, other: "_RetainedRoot") -> bool:
        return self.key > other.key


class StreamingCurvatureTopB:
    """Online exact top-B selector for row-partitioned curvature roots."""

    def __init__(self, *, budget: int):
        if int(budget) != budget or int(budget) <= 0:
            raise ValueError("budget must be a positive integer")
        self.budget = int(budget)
        self._capacity = self.budget + 1
        self._heap: list[_RetainedRoot] = []
        self._intervals_by_module: dict[str, list[tuple[int, int]]] = {}
        self.total_row_roots = 0
        self.total_chunks = 0
        self.max_retained = 0

    def add_chunk(
        self,
        *,
        module: str,
        row_start: int,
        row_stop: int,
        roots: Sequence[CurvatureRootPair],
    ) -> None:
        """Validate and add one collector chunk."""

        module = str(module)
        row_start = _require_int(row_start, "row_start")
        row_stop = _require_int(row_stop, "row_stop")
        if row_start < 0 or row_stop <= row_start:
            raise ValueError("chunk row range must satisfy 0 <= row_start < row_stop")
        self._validate_interval(module=module, row_start=row_start, row_stop=row_stop)
        seen_rows: set[int] = set()
        checked = list(roots)
        for root in checked:
            self._validate_root(root, module=module, row_start=row_start, row_stop=row_stop)
            if root.row in seen_rows:
                raise ValueError("chunk contains more than one root for the same row")
            seen_rows.add(root.row)
        self._intervals_by_module.setdefault(module, []).append((row_start, row_stop))
        for root in checked:
            self._offer(root)
            self.total_row_roots += 1
        self.total_chunks += 1

    def finalize(self) -> dict[str, Any]:
        """Return exact selected roots and streaming receipt."""

        if self.total_row_roots < self.budget:
            raise ValueError("not enough row roots to fill exact budget")
        retained = sorted((item.root for item in self._heap), key=_lex_key)
        selected = retained[: self.budget]
        threshold_b = _lex_key(selected[-1])
        threshold_b_plus_1 = _lex_key(retained[self.budget]) if len(retained) > self.budget else None
        linear_sums = _fold_sums(selected, "fold_linear")
        quadratic_sums = _fold_sums(selected, "fold_quadratic_energy")
        penalty_sums = _fold_sums(selected, "fold_penalty")
        majorized_sums = _fold_sums(selected, "fold_majorized")
        for fold in range(2):
            if not math.isclose(majorized_sums[fold], linear_sums[fold] + penalty_sums[fold], rel_tol=0.0, abs_tol=1e-10):
                raise RuntimeError("aggregate majorized accounting is inconsistent")
        selected_ids = [root.id for root in selected]
        receipt = {
            "protocol": PROTOCOL,
            "budget": self.budget,
            "total_row_roots": self.total_row_roots,
            "total_chunks": self.total_chunks,
            "selected_count": len(selected),
            "max_retained": self.max_retained,
            "retained_bound": self._capacity,
            "materialized_pairs": 0,
            "materialized_pairs0": True,
            "selected_U_majorized": float(sum(root.robust_cost for root in selected)),
            "selected_linear_fold_sums": list(linear_sums),
            "selected_quadratic_energy_fold_sums": list(quadratic_sums),
            "selected_penalty_fold_sums": list(penalty_sums),
            "selected_majorized_fold_sums": list(majorized_sums),
            "threshold_B": list(threshold_b),
            "threshold_B_plus_1": list(threshold_b_plus_1) if threshold_b_plus_1 is not None else None,
            "selected_ids_sha256": json_sha256(selected_ids),
            "exact_top_b_claimed": True,
            "exact_top_b_reason": "streaming_row_partitioned_local_majorizer_only",
            "cross_row_conflicts_present": False,
            "local_curvature_surrogate_only": True,
            "transformer_nll_certificate": False,
            "interval_count_by_module": {module: len(intervals) for module, intervals in sorted(self._intervals_by_module.items())},
        }
        return {
            "protocol": PROTOCOL,
            "selected": selected,
            "selected_ids": selected_ids,
            "receipt": receipt,
            "certificate": {
                "threshold_B": list(threshold_b),
                "threshold_B_plus_1": list(threshold_b_plus_1) if threshold_b_plus_1 is not None else None,
                "all_unselected_ge_threshold_B_plus_1": True,
                "exact_top_b_claimed": True,
                "exact_top_b_reason": "streaming_row_partitioned_local_majorizer_only",
                "local_curvature_surrogate_only": True,
                "transformer_nll_certificate": False,
            },
        }

    def _offer(self, root: CurvatureRootPair) -> None:
        item = _RetainedRoot(_lex_key(root), root)
        if len(self._heap) < self._capacity:
            heapq.heappush(self._heap, item)
        elif item.key < self._heap[0].key:
            heapq.heapreplace(self._heap, item)
        self.max_retained = max(self.max_retained, len(self._heap))

    def _validate_interval(self, *, module: str, row_start: int, row_stop: int) -> None:
        intervals = self._intervals_by_module.get(module, [])
        for old_start, old_stop in intervals:
            if row_start < old_stop and old_start < row_stop:
                raise ValueError(f"overlapping chunk row interval for module {module}: {(row_start, row_stop)} overlaps {(old_start, old_stop)}")

    @staticmethod
    def _validate_root(root: CurvatureRootPair, *, module: str, row_start: int, row_stop: int) -> None:
        if not isinstance(root, CurvatureRootPair):
            raise TypeError("roots must be CurvatureRootPair instances")
        if root.module != module:
            raise ValueError("root.module must match chunk module")
        if root.row < row_start or root.row >= row_stop:
            raise ValueError("root row must lie inside chunk row range")
        if root.conflict_keys:
            raise ValueError("conflict_keys must be empty for pure row partition streaming top-B")
        _validate_root_scores(root)


def streaming_curvature_top_b_from_chunks(
    chunks: Sequence[Mapping[str, Any]],
    *,
    budget: int,
) -> dict[str, Any]:
    """Convenience wrapper for tests and CPU callers with chunk dictionaries."""

    selector = StreamingCurvatureTopB(budget=budget)
    for chunk in chunks:
        selector.add_chunk(
            module=str(chunk["module"]),
            row_start=chunk["row_start"],
            row_stop=chunk["row_stop"],
            roots=chunk["roots"],
        )
    return selector.finalize()


def _require_int(value: int, label: str) -> int:
    parsed = int(value)
    if parsed != value:
        raise ValueError(f"{label} must be an integer")
    return parsed


def _validate_root_scores(root: CurvatureRootPair) -> None:
    tuples = (root.fold_linear, root.fold_quadratic_energy, root.fold_penalty, root.fold_majorized)
    if any(len(item) != 2 for item in tuples):
        raise ValueError("root score tuples must contain exactly two folds")
    linear = tuple(float(value) for value in root.fold_linear)
    quadratic = tuple(float(value) for value in root.fold_quadratic_energy)
    penalty = tuple(float(value) for value in root.fold_penalty)
    majorized = tuple(float(value) for value in root.fold_majorized)
    values = (*linear, *quadratic, *penalty, *majorized, float(root.robust_cost), float(root.mean_cost))
    if any(not math.isfinite(value) for value in values):
        raise ValueError("root scores must be finite")
    if any(value < 0.0 for value in quadratic):
        raise ValueError("root quadratic energies must be nonnegative")
    if any(value < 0.0 for value in penalty):
        raise ValueError("root penalties must be nonnegative")
    for fold in range(2):
        if not math.isclose(majorized[fold], linear[fold] + penalty[fold], rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("root fold_majorized inconsistent with linear plus penalty")
    if not math.isclose(float(root.robust_cost), max(majorized), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("root robust_cost inconsistent with fold_majorized")
    if not math.isclose(float(root.mean_cost), sum(majorized) / 2.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("root mean_cost inconsistent with fold_majorized")
    if root.robust_cost >= 0.0 or majorized[0] >= 0.0 or majorized[1] >= 0.0:
        raise ValueError("root is not strict-safe under the local majorizer")


def _fold_sums(roots: Sequence[CurvatureRootPair], attribute: str) -> tuple[float, float]:
    values = [getattr(root, attribute) for root in roots]
    return (float(sum(item[0] for item in values)), float(sum(item[1] for item in values)))
