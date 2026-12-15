"""Pure CPU core for Anchor-Safe Reached Exchange (ASRE).

ASRE uses the same four-endpoint safety set as SHRE: every accepted one-for-one
exchange must strictly lower anchor fold 0/1 and applied-base fold 0/1 signed
surrogates.  Within that safe set it ranks exchanges by the applied-base
endpoint first, treating anchor as a hard safety constraint rather than the
primary utility.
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


PROTOCOL = "anchor_safe_reached_exchange"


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


def asre_score_sums(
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


def _rank_from_delta(delta: Sequence[float], out_id: str, in_id: str) -> tuple[float, float, float, float, str, str]:
    anchor = (float(delta[0]), float(delta[1]))
    base = (float(delta[2]), float(delta[3]))
    return (
        max(base),
        sum(base) / 2.0,
        max(anchor),
        sum(anchor) / 2.0,
        out_id,
        in_id,
    )


def best_anchor_safe_reached_exchange(
    bank: RSECandidateBank,
    selected_indices: Sequence[int],
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    *,
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any] | None:
    """Return the next deterministic ASRE exchange, or ``None``.

    Candidate exchanges must satisfy all four deltas ``< -tolerance``.  The
    fixed ranking key is ``(max base2, mean base2, max anchor2, mean anchor2,
    out_id, in_id)``.
    """

    selected = set(selected_indices)
    selected_counts = selected_resource_counts(bank, selected_indices)
    ids = bank.ids
    best: tuple[tuple[float, float, float, float, str, str], int, int, tuple[float, float, float, float]] | None = None
    for out_index in sorted(selected_indices, key=lambda index: ids[index]):
        blocked = blocked_candidates_after_out(bank, selected_counts, out_index)
        out_id = ids[out_index]
        for in_index, in_id in enumerate(ids):
            if in_index in selected or in_index in blocked:
                continue
            delta = _four_deltas(anchor_scores, base_scores, out_index, in_index)
            if all(value < -float(tolerance) for value in delta):
                rank = _rank_from_delta(delta, out_id, in_id)
                row = (rank, out_index, in_index, delta)
                if best is None or row[0] < best[0]:
                    best = row
    if best is None:
        return None
    rank, out_index, in_index, delta = best
    return {
        "out_index": out_index,
        "in_index": in_index,
        "out_id": rank[4],
        "in_id": rank[5],
        "four_delta": _delta_payload(delta),
        "max_base2": float(rank[0]),
        "mean_base2": float(rank[1]),
        "max_anchor2": float(rank[2]),
        "mean_anchor2": float(rank[3]),
        "rank_key": [float(rank[0]), float(rank[1]), float(rank[2]), float(rank[3]), rank[4], rank[5]],
    }


def _sign(value: float, *, tolerance: float) -> int:
    if value < -tolerance:
        return -1
    if value > tolerance:
        return 1
    return 0


def anchor_safe_reached_diagnostics(
    bank: RSECandidateBank,
    base_indices: Sequence[int],
    *,
    anchor_scores: Sequence[Sequence[float]],
    base_scores: Sequence[Sequence[float]],
    tolerance: float = RSE_TOLERANCE,
) -> dict[str, Any]:
    selected = set(base_indices)
    selected_counts = selected_resource_counts(bank, base_indices)
    feasible_count = 0
    anchor_dual_descent = 0
    base_dual_descent = 0
    asre_safe_descent = 0
    anchor_safety_rejects = 0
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
            safe = anchor_down and base_down
            anchor_dual_descent += int(anchor_down)
            base_dual_descent += int(base_down)
            asre_safe_descent += int(safe)
            anchor_safety_rejects += int(base_down and not anchor_down)
            endpoint_disagreement += int(anchor_down != base_down)
            for fold in range(2):
                fold_sign_flips[fold] += int(
                    _sign(delta[fold], tolerance=tolerance) != _sign(delta[fold + 2], tolerance=tolerance)
                )
            if safe:
                rank = _rank_from_delta(delta, bank.ids[out_index], bank.ids[in_index])
                row = [float(rank[0]), float(rank[1]), float(rank[2]), float(rank[3]), rank[4], rank[5]]
                if best_rank_key is None or tuple(row) < tuple(best_rank_key):
                    best_rank_key = row
    return {
        "initial_feasible_exchange_count": feasible_count,
        "anchor_dual_descent_count": anchor_dual_descent,
        "base_dual_descent_count": base_dual_descent,
        "asre_safe_descent_count": asre_safe_descent,
        "asre_safe_descent_rate": None if feasible_count == 0 else asre_safe_descent / feasible_count,
        "anchor_safety_reject_count": anchor_safety_rejects,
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


def anchor_safe_reached_exchange_path(
    candidates: Sequence[TransportCandidate],
    *,
    base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    base_scores_by_id: Mapping[str, Sequence[float]],
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    tolerance: float = RSE_TOLERANCE,
    prefix_radii: Sequence[int] = PREFIX_RADII,
) -> dict[str, Any]:
    """Run deterministic ASRE from a fixed base selection."""

    bank = build_candidate_bank(candidates)
    base_indices = sorted(base_indices_from_ids(bank, base_ids), key=lambda index: bank.ids[index])
    anchor_scores = aligned_scores(bank, anchor_scores_by_id)
    base_scores = aligned_scores(bank, base_scores_by_id)
    selected = list(base_indices)
    current_sums = asre_score_sums(anchor_scores, base_scores, selected)
    history: list[dict[str, Any]] = []
    for step in range(max_exchanges):
        exchange = best_anchor_safe_reached_exchange(
            bank,
            selected,
            anchor_scores,
            base_scores,
            tolerance=tolerance,
        )
        if exchange is None:
            break
        next_selected = apply_exchange(selected, int(exchange["out_index"]), int(exchange["in_index"]))
        next_sums = asre_score_sums(anchor_scores, base_scores, next_selected)
        if not all(after < before for before, after in zip(current_sums["flat"], next_sums["flat"])):
            raise RuntimeError("accepted ASRE exchange did not strictly decrease all four surrogate sums")
        history.append(
            {
                **exchange,
                "step": step,
                "asre_score_sums_before": current_sums,
                "asre_score_sums_after": next_sums,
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
            "asre_score_sums": asre_score_sums(anchor_scores, base_scores, indices),
        }
    return {
        "protocol": PROTOCOL,
        "base_transport_ids": [bank.ids[index] for index in base_indices],
        "exchange_history": history,
        "final_transport_ids": [bank.ids[index] for index in selected],
        "final_asre_score_sums": current_sums,
        "prefix_selections": prefixes,
        "anchor_safe_reached_diagnostics": anchor_safe_reached_diagnostics(
            bank,
            base_indices,
            anchor_scores=anchor_scores,
            base_scores=base_scores,
            tolerance=tolerance,
        ),
        "stopped_reason": "max_exchanges" if len(history) == max_exchanges else "no_certified_anchor_safe_reached_exchange",
        "tolerance": float(tolerance),
    }
