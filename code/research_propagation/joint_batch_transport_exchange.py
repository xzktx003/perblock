"""Certified aggregate-safe batch exchange over a row-partition transport bank."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from research_propagation.root_lattice_code_transport import TransportCandidate


VERSION = "joint_batch_transport_exchange_v1"


@dataclass(frozen=True)
class BatchExchangeResult:
    selected_ids: tuple[str, ...]
    added_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]
    four_delta: tuple[float, float, float, float]
    weight: tuple[float, float, float, float]
    addition_budget: int
    scalar_objective: float
    safe_matching_size: int
    aggregate_compensation_required: bool
    certificate_hash: str


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(payload: Any) -> str:
    return hashlib.sha256(_normal_json(payload).encode()).hexdigest()


def _score4(
    candidate_id: str,
    anchor_scores: Mapping[str, Sequence[float]],
    reached_scores: Mapping[str, Sequence[float]],
) -> tuple[float, float, float, float]:
    anchor = anchor_scores[candidate_id]
    reached = reached_scores[candidate_id]
    if len(anchor) != 2 or len(reached) != 2:
        raise ValueError("every candidate requires two anchor and two reached scores")
    values = tuple(float(value) for value in (*anchor, *reached))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("scores must be finite")
    return values  # type: ignore[return-value]


def _sum4(ids: Sequence[str], scores: Mapping[str, tuple[float, float, float, float]]) -> tuple[float, ...]:
    return tuple(sum(scores[item][axis] for item in ids) for axis in range(4))


def _row(candidate: TransportCandidate) -> tuple[str, int]:
    return (str(candidate.coord_a[0]), int(candidate.coord_a[1]))


def _resource_set(ids: Sequence[str], by_id: Mapping[str, TransportCandidate]) -> set[str]:
    resources: set[str] = set()
    for candidate_id in ids:
        candidate = by_id[candidate_id]
        overlap = resources.intersection(candidate.conflict_keys)
        if overlap:
            raise ValueError(f"selection is infeasible; shared resources: {sorted(overlap)[:3]}")
        resources.update(candidate.conflict_keys)
    return resources


def _maximum_safe_matching(
    *,
    added: Sequence[str],
    removed: Sequence[str],
    base_ids: Sequence[str],
    by_id: Mapping[str, TransportCandidate],
    scores: Mapping[str, tuple[float, float, float, float]],
    tolerance: float,
) -> int:
    base_set = set(base_ids)
    edges: dict[str, list[str]] = {}
    for added_id in added:
        candidates = []
        for removed_id in removed:
            remaining = sorted(base_set - {removed_id})
            remaining_resources = _resource_set(remaining, by_id)
            if remaining_resources.intersection(by_id[added_id].conflict_keys):
                continue
            delta = tuple(scores[added_id][axis] - scores[removed_id][axis] for axis in range(4))
            if all(value < -tolerance for value in delta):
                candidates.append(removed_id)
        edges[added_id] = sorted(candidates)

    matched: dict[str, str] = {}

    def augment(added_id: str, seen: set[str]) -> bool:
        for removed_id in edges[added_id]:
            if removed_id in seen:
                continue
            seen.add(removed_id)
            incumbent = matched.get(removed_id)
            if incumbent is None or augment(incumbent, seen):
                matched[removed_id] = added_id
                return True
        return False

    return sum(augment(added_id, set()) for added_id in sorted(added))


def solve_scalarized_batch_exchange(
    candidates: Sequence[TransportCandidate],
    *,
    base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    reached_scores_by_id: Mapping[str, Sequence[float]],
    weights: Sequence[Sequence[float]],
    max_additions: int = 16,
    tolerance: float = 1e-12,
) -> BatchExchangeResult | None:
    """Search exact scalarized row-partition optima and certify aggregate safety.

    The DP is exact for each supplied non-negative scalarization and every
    addition budget ``1..max_additions``.  The returned set is certified only
    for its measured four aggregate score sums; no completeness claim is made
    over the multi-objective feasible family.
    """

    if max_additions <= 0:
        raise ValueError("max_additions must be positive")
    by_id = {candidate.id: candidate for candidate in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("candidate ids must be unique")
    canonical_base = tuple(str(item) for item in base_ids)
    if len(canonical_base) != len(set(canonical_base)) or not canonical_base:
        raise ValueError("base_ids must be non-empty and unique")
    missing = [item for item in canonical_base if item not in by_id]
    if missing:
        raise ValueError(f"base ids missing from candidates: {missing[:3]}")
    _resource_set(canonical_base, by_id)
    base_set = set(canonical_base)
    scores = {
        candidate_id: _score4(candidate_id, anchor_scores_by_id, reached_scores_by_id)
        for candidate_id in by_id
    }
    base_sums = _sum4(canonical_base, scores)

    groups: dict[tuple[str, int], list[str]] = {}
    for candidate in candidates:
        groups.setdefault(_row(candidate), []).append(candidate.id)
    ordered_groups = [(row, sorted(ids)) for row, ids in sorted(groups.items())]
    final_count = len(canonical_base)
    best_result: BatchExchangeResult | None = None

    for raw_weight in weights:
        if len(raw_weight) != 4:
            raise ValueError("each scalarization weight must have four entries")
        weight = tuple(float(value) for value in raw_weight)
        if not all(math.isfinite(value) and value >= 0.0 for value in weight) or sum(weight) <= 0.0:
            raise ValueError("weights must be finite, non-negative, and nonzero")
        total = sum(weight)
        weight = tuple(value / total for value in weight)
        scalar = {candidate_id: sum(weight[axis] * scores[candidate_id][axis] for axis in range(4)) for candidate_id in by_id}

        shape = (final_count + 1, max_additions + 1)
        dp = np.full(shape, np.inf, dtype=np.float64)
        dp[0, 0] = 0.0
        choices = np.full((len(ordered_groups), *shape), -1, dtype=np.int8)
        group_options: list[list[tuple[str | None, int, int, float]]] = []

        for group_index, (_row_key, ids) in enumerate(ordered_groups):
            base_options = [item for item in ids if item in base_set]
            if len(base_options) > 1:
                raise ValueError("base violates row partition")
            nonbase_options = [item for item in ids if item not in base_set]
            options: list[tuple[str | None, int, int, float]] = [(None, 0, 0, 0.0)]
            if base_options:
                item = base_options[0]
                options.append((item, 1, 0, scalar[item]))
            if nonbase_options:
                item = min(nonbase_options, key=lambda candidate_id: (scalar[candidate_id], candidate_id))
                options.append((item, 1, 1, scalar[item]))
            group_options.append(options)
            new = np.full(shape, np.inf, dtype=np.float64)
            selected_choice = np.full(shape, -1, dtype=np.int8)
            for option_index, (_candidate_id, count_inc, add_inc, option_cost) in enumerate(options):
                source = dp[: final_count + 1 - count_inc, : max_additions + 1 - add_inc]
                target = new[count_inc:, add_inc:]
                proposed = source + option_cost
                better = proposed < target
                target[better] = proposed[better]
                selected = selected_choice[count_inc:, add_inc:]
                selected[better] = option_index
            dp = new
            choices[group_index] = selected_choice

        for addition_budget in range(1, max_additions + 1):
            if not math.isfinite(float(dp[final_count, addition_budget])):
                continue
            selected_ids: list[str] = []
            count = final_count
            additions = addition_budget
            for group_index in range(len(ordered_groups) - 1, -1, -1):
                option_index = int(choices[group_index, count, additions])
                if option_index < 0:
                    raise RuntimeError("DP backpointer is missing")
                candidate_id, count_inc, add_inc, _cost = group_options[group_index][option_index]
                if candidate_id is not None:
                    selected_ids.append(candidate_id)
                count -= count_inc
                additions -= add_inc
            if count != 0 or additions != 0:
                raise RuntimeError("DP reconstruction did not reach origin")
            selected_ids = sorted(selected_ids)
            _resource_set(selected_ids, by_id)
            selected_sums = _sum4(selected_ids, scores)
            delta = tuple(selected_sums[axis] - base_sums[axis] for axis in range(4))
            if not all(value < -tolerance for value in delta):
                continue
            added = tuple(sorted(set(selected_ids) - base_set))
            removed = tuple(sorted(base_set - set(selected_ids)))
            if len(added) != addition_budget or len(removed) != addition_budget:
                raise RuntimeError("addition/removal budget mismatch")
            matching = _maximum_safe_matching(
                added=added,
                removed=removed,
                base_ids=canonical_base,
                by_id=by_id,
                scores=scores,
                tolerance=tolerance,
            )
            payload = {
                "version": VERSION,
                "selected_ids": selected_ids,
                "added_ids": added,
                "removed_ids": removed,
                "four_delta": delta,
                "weight": weight,
                "addition_budget": addition_budget,
                "scalar_objective": float(dp[final_count, addition_budget]),
                "safe_matching_size": matching,
                "aggregate_compensation_required": matching < addition_budget,
            }
            result = BatchExchangeResult(
                selected_ids=tuple(selected_ids),
                added_ids=added,
                removed_ids=removed,
                four_delta=delta,  # type: ignore[arg-type]
                weight=weight,  # type: ignore[arg-type]
                addition_budget=addition_budget,
                scalar_objective=float(dp[final_count, addition_budget]),
                safe_matching_size=matching,
                aggregate_compensation_required=matching < addition_budget,
                certificate_hash=_hash(payload),
            )
            rank = (max(delta), sum(delta) / 4.0, -addition_budget, result.selected_ids)
            if best_result is None:
                best_result = result
            else:
                incumbent_rank = (
                    max(best_result.four_delta),
                    sum(best_result.four_delta) / 4.0,
                    -best_result.addition_budget,
                    best_result.selected_ids,
                )
                if rank < incumbent_rank:
                    best_result = result
    return best_result

