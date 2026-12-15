"""Pure CPU core for State-Hull Robust Exchange (SHRE).

SHRE starts from a fixed feasible AQCT/PEX base selection and performs
deterministic one-for-one exchanges.  A proposed exchange must strictly improve
all four first-order surrogate endpoints: anchor fold 0/1 and applied-base fold
0/1.  This is a small mathematical core only; it does not load models, tensors,
or GPU state.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from research_propagation.reached_state_exchange import (
    DEFAULT_MAX_EXCHANGES,
    PREFIX_RADII,
    RSE_TOLERANCE,
    RSECandidateBank,
    aligned_scores,
    apply_exchange,
    base_indices_from_ids,
    blocked_candidates_after_out,
    build_candidate_bank,
    score_sums,
    selected_resource_counts,
)
from research_propagation.root_lattice_code_transport import TransportCandidate


PROTOCOL = "state_hull_robust_exchange"
STATE_ORDER = ("anchor", "base")
FOLD_ORDER = ("fold0", "fold1")


def _four_deltas(
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    out_index: int,
    in_index: int,
) -> tuple[float, float, float, float]:
    return (
        float(anchor_scores[in_index][0]) - float(anchor_scores[out_index][0]),
        float(anchor_scores[in_index][1]) - float(anchor_scores[out_index][1]),
        float(base_scores[in_index][0]) - float(base_scores[out_index][0]),
        float(base_scores[in_index][1]) - float(base_scores[out_index][1]),
    )


def _delta_payload(delta: Sequence[float]) -> dict[str, list[float]]:
    return {
        "anchor": [float(delta[0]), float(delta[1])],
        "base": [float(delta[2]), float(delta[3])],
        "flat": [float(value) for value in delta],
    }


def state_hull_score_sums(
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    selected_indices: Sequence[int],
) -> dict[str, list[float]]:
    anchor = score_sums(anchor_scores, selected_indices)
    base = score_sums(base_scores, selected_indices)
    return {
        "anchor": [float(anchor[0]), float(anchor[1])],
        "base": [float(base[0]), float(base[1])],
        "flat": [float(anchor[0]), float(anchor[1]), float(base[0]), float(base[1])],
    }


def best_state_hull_exchange(
    bank: RSECandidateBank,
    selected_indices: Sequence[int],
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    *,
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any] | None:
    """Return the next deterministic SHRE exchange, or ``None``.

    Ranking key is exactly ``(max4, mean4, out_id, in_id)`` among currently
    feasible one-for-one exchanges whose four state/fold deltas are all below
    ``-tolerance``.
    """

    selected = set(selected_indices)
    selected_counts = selected_resource_counts(bank, selected_indices)
    ids = bank.ids
    best: tuple[float, float, str, str, int, int, tuple[float, float, float, float]] | None = None
    for out_index in sorted(selected_indices, key=lambda index: ids[index]):
        blocked = blocked_candidates_after_out(bank, selected_counts, out_index)
        out_id = ids[out_index]
        for in_index, in_id in enumerate(ids):
            if in_index in selected or in_index in blocked:
                continue
            delta = _four_deltas(anchor_scores, base_scores, out_index, in_index)
            max_delta = max(delta)
            if all(value < -float(tolerance) for value in delta):
                mean_delta = sum(delta) / 4.0
                row = (max_delta, mean_delta, out_id, in_id, out_index, in_index, delta)
                if best is None or row[:4] < best[:4]:
                    best = row
    if best is None:
        return None
    max_delta, mean_delta, out_id, in_id, out_index, in_index, delta = best
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": out_id,
        "in_id": in_id,
        "four_delta": _delta_payload(delta),
        "max4": float(max_delta),
        "mean4": float(mean_delta),
        "rank_key": [float(max_delta), float(mean_delta), out_id, in_id],
    }


def _sign(value: float, *, tolerance: float) -> int:
    if value < -tolerance:
        return -1
    if value > tolerance:
        return 1
    return 0


def state_hull_diagnostics(
    bank: RSECandidateBank,
    base_indices: Sequence[int],
    *,
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any]:
    """Aggregate initial feasible-exchange state-hull diagnostics."""

    selected = set(base_indices)
    selected_counts = selected_resource_counts(bank, base_indices)
    feasible_count = 0
    anchor_dual_descent = 0
    base_dual_descent = 0
    state_hull_descent = 0
    endpoint_disagreement = 0
    fold_sign_flips = [0, 0]
    best_rank_key: list[Any] | None = None
    for out_index in sorted(base_indices, key=lambda index: bank.ids[index]):
        blocked = blocked_candidates_after_out(bank, selected_counts, out_index)
        for in_index in range(len(bank.ids)):
            if in_index in selected or in_index in blocked:
                continue
            feasible_count += 1
            delta = _four_deltas(anchor_scores, base_scores, out_index, in_index)
            anchor_down = delta[0] < -tolerance and delta[1] < -tolerance
            base_down = delta[2] < -tolerance and delta[3] < -tolerance
            hull_down = anchor_down and base_down
            anchor_dual_descent += int(anchor_down)
            base_dual_descent += int(base_down)
            state_hull_descent += int(hull_down)
            endpoint_disagreement += int(anchor_down != base_down)
            for fold in range(2):
                fold_sign_flips[fold] += int(
                    _sign(delta[fold], tolerance=tolerance) != _sign(delta[fold + 2], tolerance=tolerance)
                )
            if hull_down:
                max4 = max(delta)
                mean4 = sum(delta) / 4.0
                rank_key = [float(max4), float(mean4), bank.ids[out_index], bank.ids[in_index]]
                if best_rank_key is None or tuple(rank_key) < tuple(best_rank_key):
                    best_rank_key = rank_key
    return {
        "initial_feasible_exchange_count": feasible_count,
        "anchor_dual_descent_count": anchor_dual_descent,
        "base_dual_descent_count": base_dual_descent,
        "state_hull_descent_count": state_hull_descent,
        "state_hull_descent_rate": None if feasible_count == 0 else state_hull_descent / feasible_count,
        "endpoint_dual_descent_disagreement_count": endpoint_disagreement,
        "endpoint_dual_descent_disagreement_rate": None if feasible_count == 0 else endpoint_disagreement / feasible_count,
        "fold_sign_flip_rate": [
            None if feasible_count == 0 else fold_sign_flips[fold] / feasible_count for fold in range(2)
        ],
        "best_initial_rank_key": best_rank_key,
        "tolerance": float(tolerance),
    }


def _prefix_ids(
    bank: RSECandidateBank,
    base_indices: Sequence[int],
    history: Sequence[Mapping[str, Any]],
    radius: int,
) -> list[str]:
    selected = list(base_indices)
    for exchange in history[:radius]:
        selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
    return [bank.ids[index] for index in selected]


def state_hull_exchange_path(
    candidates: Sequence[TransportCandidate],
    *,
    base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    base_scores_by_id: Mapping[str, Sequence[float]],
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    tolerance: float = RSE_TOLERANCE,
    prefix_radii: Sequence[int] = PREFIX_RADII,
) -> dict[str, Any]:
    """Run deterministic State-Hull Robust Exchange from a fixed base."""

    bank = build_candidate_bank(candidates)
    base_indices = sorted(base_indices_from_ids(bank, base_ids), key=lambda index: bank.ids[index])
    anchor_scores = aligned_scores(bank, anchor_scores_by_id)
    base_scores = aligned_scores(bank, base_scores_by_id)
    selected = list(base_indices)
    current_sums = state_hull_score_sums(anchor_scores, base_scores, selected)
    history: list[dict[str, Any]] = []
    for step in range(max_exchanges):
        exchange = best_state_hull_exchange(
            bank,
            selected,
            anchor_scores,
            base_scores,
            tolerance=tolerance,
        )
        if exchange is None:
            break
        next_selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
        next_sums = state_hull_score_sums(anchor_scores, base_scores, next_selected)
        if not all(after < before for before, after in zip(current_sums["flat"], next_sums["flat"])):
            raise RuntimeError("accepted SHRE exchange did not strictly decrease all four surrogate sums")
        history.append(
            {
                **exchange,
                "step": step,
                "state_hull_score_sums_before": current_sums,
                "state_hull_score_sums_after": next_sums,
            }
        )
        selected = next_selected
        current_sums = next_sums
    prefixes: dict[str, dict[str, Any]] = {}
    for radius in prefix_radii:
        applied = min(int(radius), len(history))
        ids = _prefix_ids(bank, base_indices, history, applied)
        indices = [bank.index_by_id[item] for item in ids]
        prefixes[str(radius)] = {
            "requested_radius": int(radius),
            "applied_exchanges": applied,
            "transport_ids": ids,
            "state_hull_score_sums": state_hull_score_sums(anchor_scores, base_scores, indices),
        }
    return {
        "protocol": PROTOCOL,
        "base_transport_ids": [bank.ids[index] for index in base_indices],
        "exchange_history": history,
        "final_transport_ids": [bank.ids[index] for index in selected],
        "final_state_hull_score_sums": current_sums,
        "prefix_selections": prefixes,
        "state_hull_diagnostics": state_hull_diagnostics(
            bank,
            base_indices,
            anchor_scores=anchor_scores,
            base_scores=base_scores,
            tolerance=tolerance,
        ),
        "stopped_reason": "max_exchanges" if len(history) == max_exchanges else "no_certified_state_hull_exchange",
        "tolerance": float(tolerance),
    }
