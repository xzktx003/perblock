"""Pure CPU core for Reached-State Exchange AQCT (RSE-AQCT).

The core follows
``report/reached_state_exchange_aqct_protocol_20260914-231928.md``.  It takes a
fixed Linear128 base selection and two-fold signed transport scores measured at
the reached state, then performs deterministic one-for-one base exchanges.  It
also reports aggregate anchor-vs-reached diagnostics over the initially feasible
exchange set without storing full B×N exchange details.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from research_propagation.root_lattice_code_transport import TransportCandidate, validate_transport_candidates


DEFAULT_MAX_EXCHANGES = 16
RSE_TOLERANCE = 1e-12
PREFIX_RADII = (0, 1, 2, 4, 8, 16)


@dataclass(frozen=True)
class RSECandidateBank:
    ids: tuple[str, ...]
    candidates: tuple[TransportCandidate, ...]
    index_by_id: Mapping[str, int]
    resource_ids: tuple[frozenset[int], ...]
    resource_labels: tuple[str, ...]
    resource_to_candidate_indices: Mapping[int, frozenset[int]]


def build_candidate_bank(candidates: Sequence[TransportCandidate]) -> RSECandidateBank:
    ordered = tuple(sorted(candidates, key=lambda item: item.id))
    validate_transport_candidates(ordered)
    if any(len(candidate.fold_linear) != 2 for candidate in ordered):
        raise ValueError("RSE-AQCT requires exactly two construction folds")
    ids = tuple(candidate.id for candidate in ordered)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate ids")
    resource_labels_by_candidate = tuple(tuple(_candidate_resource_labels(candidate)) for candidate in ordered)
    all_labels = tuple(sorted({label for labels in resource_labels_by_candidate for label in labels}))
    resource_index = {label: index for index, label in enumerate(all_labels)}
    resource_ids = tuple(frozenset(resource_index[label] for label in labels) for labels in resource_labels_by_candidate)
    resource_to_candidates: dict[int, set[int]] = {}
    for candidate_index, resources in enumerate(resource_ids):
        for resource in resources:
            resource_to_candidates.setdefault(resource, set()).add(candidate_index)
    return RSECandidateBank(
        ids=ids,
        candidates=ordered,
        index_by_id={item: idx for idx, item in enumerate(ids)},
        resource_ids=resource_ids,
        resource_labels=all_labels,
        resource_to_candidate_indices={
            resource: frozenset(indices) for resource, indices in resource_to_candidates.items()
        },
    )


def _row_key(candidate: TransportCandidate) -> tuple[str, int]:
    return (candidate.coord_a[0], candidate.coord_a[1])


def _coordinate_keys(candidate: TransportCandidate) -> tuple[tuple[str, int, int, int], tuple[str, int, int, int]]:
    return (candidate.coord_a, candidate.coord_b)


def _candidate_resource_labels(candidate: TransportCandidate) -> list[str]:
    row_module, row = _row_key(candidate)
    labels = [f"row:{row_module}:{row}"]
    labels.extend(f"coord:{coord[0]}:{coord[1]}:{coord[2]}:{coord[3]}" for coord in _coordinate_keys(candidate))
    labels.extend(f"conflict:{key}" for key in candidate.conflict_keys)
    return labels


def _score_tuple(value: Sequence[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError("RSE signed scores must have exactly two folds")
    left = float(value[0])
    right = float(value[1])
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError("RSE signed scores must be finite")
    return (left, right)


def aligned_scores(bank: RSECandidateBank, scores_by_id: Mapping[str, Sequence[float]]) -> tuple[tuple[float, float], ...]:
    missing = [candidate_id for candidate_id in bank.ids if candidate_id not in scores_by_id]
    if missing:
        raise ValueError(f"scores missing candidate ids: {missing[:3]}")
    return tuple(_score_tuple(scores_by_id[candidate_id]) for candidate_id in bank.ids)


def validate_selection(bank: RSECandidateBank, selected_indices: Sequence[int]) -> None:
    seen: set[int] = set()
    resources: set[int] = set()
    for index in selected_indices:
        if index in seen:
            raise ValueError("selection contains duplicate transport")
        seen.add(index)
        overlap = resources.intersection(bank.resource_ids[index])
        if overlap:
            labels = [bank.resource_labels[item] for item in overlap]
            if any(label.startswith("row:") for label in labels):
                raise ValueError("selection repeats a module row")
            if any(label.startswith("coord:") for label in labels):
                raise ValueError("selection repeats a code coordinate")
            raise ValueError("selection repeats a conflict key")
        resources.update(bank.resource_ids[index])


def base_indices_from_ids(bank: RSECandidateBank, base_ids: Sequence[str]) -> list[int]:
    if len(base_ids) != len(set(base_ids)):
        raise ValueError("base ids contain duplicates")
    try:
        indices = [bank.index_by_id[str(candidate_id)] for candidate_id in base_ids]
    except KeyError as exc:
        raise ValueError(f"base id not present in candidate bank: {exc}") from exc
    validate_selection(bank, indices)
    return indices


def exchange_is_feasible(bank: RSECandidateBank, selected_indices: Sequence[int], out_index: int, in_index: int) -> bool:
    if out_index not in selected_indices or in_index in selected_indices:
        return False
    counts = selected_resource_counts(bank, selected_indices)
    return candidate_feasible_after_out(bank, counts, out_index, in_index)


def selected_resource_counts(bank: RSECandidateBank, selected_indices: Sequence[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for index in selected_indices:
        for resource in bank.resource_ids[index]:
            counts[resource] = counts.get(resource, 0) + 1
    return counts


def candidate_feasible_after_out(
    bank: RSECandidateBank,
    selected_counts: Mapping[int, int],
    out_index: int,
    in_index: int,
) -> bool:
    out_resources = bank.resource_ids[out_index]
    for resource in bank.resource_ids[in_index]:
        count = int(selected_counts.get(resource, 0))
        if resource in out_resources:
            count -= 1
        if count > 0:
            return False
    return True


def blocked_resources_after_out(
    bank: RSECandidateBank,
    selected_counts: Mapping[int, int],
    out_index: int,
) -> set[int]:
    out_resources = bank.resource_ids[out_index]
    return {
        resource
        for resource, count in selected_counts.items()
        if int(count) - (1 if resource in out_resources else 0) > 0
    }


def candidate_feasible_with_blocked(bank: RSECandidateBank, blocked_resources: set[int], in_index: int) -> bool:
    return bank.resource_ids[in_index].isdisjoint(blocked_resources)


def blocked_candidates_after_out(
    bank: RSECandidateBank,
    selected_counts: Mapping[int, int],
    out_index: int,
) -> set[int]:
    blocked: set[int] = set()
    for resource in blocked_resources_after_out(bank, selected_counts, out_index):
        blocked.update(bank.resource_to_candidate_indices.get(resource, ()))
    return blocked


def exchange_delta(scores: Sequence[Sequence[float]], out_index: int, in_index: int) -> tuple[float, float]:
    return (
        float(scores[in_index][0]) - float(scores[out_index][0]),
        float(scores[in_index][1]) - float(scores[out_index][1]),
    )


def best_reached_exchange(
    bank: RSECandidateBank,
    selected_indices: Sequence[int],
    reached_scores: Sequence[Sequence[float]],
    *,
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any] | None:
    selected = set(selected_indices)
    selected_counts = selected_resource_counts(bank, selected_indices)
    ids = bank.ids
    score0 = [float(row[0]) for row in reached_scores]
    score1 = [float(row[1]) for row in reached_scores]
    best: tuple[float, str, str, int, int, tuple[float, float]] | None = None
    for out_index in sorted(selected_indices, key=lambda index: ids[index]):
        blocked = blocked_candidates_after_out(bank, selected_counts, out_index)
        out0 = score0[out_index]
        out1 = score1[out_index]
        out_id = ids[out_index]
        for in_index, in_id in enumerate(ids):
            if in_index in selected:
                continue
            if in_index in blocked:
                continue
            delta = (score0[in_index] - out0, score1[in_index] - out1)
            max_delta = max(delta)
            if delta[0] < -float(tolerance) and delta[1] < -float(tolerance):
                row = (max_delta, out_id, in_id, out_index, in_index, delta)
                if best is None or row[:3] < best[:3]:
                    best = row
    if best is None:
        return None
    max_delta, out_id, in_id, out_index, in_index, delta = best
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": out_id,
        "in_id": in_id,
        "fold_delta": [float(delta[0]), float(delta[1])],
        "max_delta": float(max_delta),
    }


def apply_exchange(selected_indices: Sequence[int], out_index: int, in_index: int) -> list[int]:
    return [in_index if index == out_index else index for index in selected_indices]


def score_sums(scores: Sequence[Sequence[float]], selected_indices: Sequence[int]) -> tuple[float, float]:
    left = sum(float(scores[index][0]) for index in selected_indices)
    right = sum(float(scores[index][1]) for index in selected_indices)
    return (left, right)


def _sign(value: float, *, tolerance: float) -> int:
    if value < -tolerance:
        return -1
    if value > tolerance:
        return 1
    return 0


@dataclass
class _RunningPearson:
    count: int = 0
    sum_x: float = 0.0
    sum_y: float = 0.0
    sum_x2: float = 0.0
    sum_y2: float = 0.0
    sum_xy: float = 0.0

    def add(self, x: float, y: float) -> None:
        self.count += 1
        self.sum_x += x
        self.sum_y += y
        self.sum_x2 += x * x
        self.sum_y2 += y * y
        self.sum_xy += x * y

    def pearson(self) -> float | None:
        if self.count < 2:
            return None
        numerator = self.count * self.sum_xy - self.sum_x * self.sum_y
        denom_x = self.count * self.sum_x2 - self.sum_x * self.sum_x
        denom_y = self.count * self.sum_y2 - self.sum_y * self.sum_y
        if denom_x <= 0.0 or denom_y <= 0.0:
            return None
        return numerator / math.sqrt(denom_x * denom_y)


def initial_exchange_diagnostics(
    bank: RSECandidateBank,
    base_indices: Sequence[int],
    *,
    anchor_scores: Sequence[Sequence[float]],
    reached_scores: Sequence[Sequence[float]],
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any]:
    """Aggregate anchor-vs-reached statistics over initially feasible exchanges."""

    anchor_dual_descent: set[tuple[str, str]] = set()
    reached_dual_descent: set[tuple[str, str]] = set()
    fold_sign_flips = [0, 0]
    dual_sign_flips = 0
    feasible_count = 0
    selected = set(base_indices)
    selected_counts = selected_resource_counts(bank, base_indices)
    fold_stats = [_RunningPearson(), _RunningPearson()]
    robust_stats = _RunningPearson()
    ids = bank.ids
    anchor0 = [float(row[0]) for row in anchor_scores]
    anchor1 = [float(row[1]) for row in anchor_scores]
    reached0 = [float(row[0]) for row in reached_scores]
    reached1 = [float(row[1]) for row in reached_scores]
    for out_index in sorted(base_indices, key=lambda index: ids[index]):
        blocked = blocked_candidates_after_out(bank, selected_counts, out_index)
        out_anchor0 = anchor0[out_index]
        out_anchor1 = anchor1[out_index]
        out_reached0 = reached0[out_index]
        out_reached1 = reached1[out_index]
        out_id = ids[out_index]
        for in_index in range(len(bank.ids)):
            if in_index in selected:
                continue
            if in_index in blocked:
                continue
            feasible_count += 1
            pair = (out_id, ids[in_index])
            anchor_delta = (anchor0[in_index] - out_anchor0, anchor1[in_index] - out_anchor1)
            reached_delta = (reached0[in_index] - out_reached0, reached1[in_index] - out_reached1)
            fold_stats[0].add(anchor_delta[0], reached_delta[0])
            fold_stats[1].add(anchor_delta[1], reached_delta[1])
            if _sign(anchor_delta[0], tolerance=tolerance) != _sign(reached_delta[0], tolerance=tolerance):
                fold_sign_flips[0] += 1
            if _sign(anchor_delta[1], tolerance=tolerance) != _sign(reached_delta[1], tolerance=tolerance):
                fold_sign_flips[1] += 1
            robust_stats.add(max(anchor_delta), max(reached_delta))
            anchor_down = anchor_delta[0] < -tolerance and anchor_delta[1] < -tolerance
            reached_down = reached_delta[0] < -tolerance and reached_delta[1] < -tolerance
            if anchor_down:
                anchor_dual_descent.add(pair)
            if reached_down:
                reached_dual_descent.add(pair)
            if anchor_down != reached_down:
                dual_sign_flips += 1
    union = anchor_dual_descent | reached_dual_descent
    intersection = anchor_dual_descent & reached_dual_descent
    return {
        "initial_feasible_exchange_count": feasible_count,
        "fold_pearson": [fold_stats[fold].pearson() for fold in range(2)],
        "robust_delta_pearson": robust_stats.pearson(),
        "fold_sign_flip_rate": [
            None if feasible_count == 0 else fold_sign_flips[fold] / feasible_count for fold in range(2)
        ],
        "dual_descent_membership_flip_rate": None if feasible_count == 0 else dual_sign_flips / feasible_count,
        "anchor_dual_descent_count": len(anchor_dual_descent),
        "reached_dual_descent_count": len(reached_dual_descent),
        "dual_descent_jaccard": None if not union else len(intersection) / len(union),
    }


def prefix_ids(
    bank: RSECandidateBank,
    base_indices: Sequence[int],
    history: Sequence[Mapping[str, Any]],
    radius: int,
) -> list[str]:
    selected = list(base_indices)
    for exchange in history[:radius]:
        selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
    return [bank.ids[index] for index in selected]


def reached_state_exchange_path(
    candidates: Sequence[TransportCandidate],
    *,
    base_ids: Sequence[str],
    reached_scores_by_id: Mapping[str, Sequence[float]],
    anchor_scores_by_id: Mapping[str, Sequence[float]] | None = None,
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    tolerance: float = RSE_TOLERANCE,
    prefix_radii: Sequence[int] = PREFIX_RADII,
) -> dict[str, Any]:
    """Run deterministic RSE exchanges from a fixed feasible base selection."""

    bank = build_candidate_bank(candidates)
    base_indices = base_indices_from_ids(bank, base_ids)
    reached_scores = aligned_scores(bank, reached_scores_by_id)
    anchor_scores = aligned_scores(bank, anchor_scores_by_id) if anchor_scores_by_id is not None else None
    selected = list(base_indices)
    current_scores = score_sums(reached_scores, selected)
    history: list[dict[str, Any]] = []
    for step in range(max_exchanges):
        exchange = best_reached_exchange(bank, selected, reached_scores, tolerance=tolerance)
        if exchange is None:
            break
        next_selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
        next_scores = score_sums(reached_scores, next_selected)
        if not (next_scores[0] < current_scores[0] and next_scores[1] < current_scores[1]):
            raise RuntimeError("accepted RSE exchange did not strictly decrease both reached score sums")
        history.append(
            {
                **exchange,
                "step": step,
                "reached_score_sums_before": [float(current_scores[0]), float(current_scores[1])],
                "reached_score_sums_after": [float(next_scores[0]), float(next_scores[1])],
            }
        )
        selected = next_selected
        current_scores = next_scores
    prefixes = {}
    for radius in prefix_radii:
        applied = min(int(radius), len(history))
        ids = prefix_ids(bank, base_indices, history, applied)
        indices = [bank.index_by_id[item] for item in ids]
        sums = score_sums(reached_scores, indices)
        prefixes[str(radius)] = {
            "requested_radius": int(radius),
            "applied_exchanges": applied,
            "transport_ids": ids,
            "reached_score_sums": [float(sums[0]), float(sums[1])],
        }
    diagnostics = (
        initial_exchange_diagnostics(
            bank,
            base_indices,
            anchor_scores=anchor_scores,
            reached_scores=reached_scores,
            tolerance=tolerance,
        )
        if anchor_scores is not None
        else None
    )
    return {
        "protocol": "reached_state_exchange_aqct",
        "base_transport_ids": [bank.ids[index] for index in base_indices],
        "exchange_history": history,
        "final_transport_ids": [bank.ids[index] for index in selected],
        "final_reached_score_sums": [float(current_scores[0]), float(current_scores[1])],
        "prefix_selections": prefixes,
        "initial_exchange_diagnostics": diagnostics,
        "stopped_reason": "max_exchanges" if len(history) == max_exchanges else "no_certified_exchange",
        "tolerance": tolerance,
    }
