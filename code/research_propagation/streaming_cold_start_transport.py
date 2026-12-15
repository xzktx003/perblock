"""CPU core for streaming cold-start AQCT transport selection.

This module deliberately contains no GPU/model runner.  It consumes a bounded
proposal bank (for example the 512 candidates emitted by the streaming proposal
collector) plus two construction-fold anchor signed scores, then constructs an
exact-budget initial base without depending on an inherited PEX base or a large
historical candidate bank.

Stage 1 is an interpretable robust-linear selector: rank candidates by
``(max(anchor_fold0, anchor_fold1), mean(anchor), id)`` and greedily accept only
root-lattice transports that strictly improve both anchor folds and do not
share a module row, code coordinate, or explicit conflict key.

Stage 2 is a thin validation wrapper around the existing ASRE CPU core.  A GPU
orchestrator can apply the stage-1 base, collect reached/base scores for the
same bounded bank, and call this wrapper without reselecting or sweeping K.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from research_propagation.anchor_safe_reached_exchange import anchor_safe_reached_exchange_path
from research_propagation.reached_state_exchange import (
    DEFAULT_MAX_EXCHANGES,
    PREFIX_RADII,
    RSE_TOLERANCE,
    aligned_scores,
    base_indices_from_ids,
    build_candidate_bank,
)
from research_propagation.root_lattice_code_transport import TransportCandidate


PROTOCOL = "streaming_cold_start_transport"
STAGE1_POLICY = "anchor_robust_linear_strict"
DEFAULT_BUDGET = 128
DEFAULT_MAX_CANDIDATE_COUNT = 512


def json_sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _finite_pair(value: Sequence[float], *, label: str) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"{label} scores must contain exactly two folds")
    left = float(value[0])
    right = float(value[1])
    if not math.isfinite(left) or not math.isfinite(right):
        raise ValueError(f"{label} scores must be finite")
    return (left, right)


def _mean(pair: tuple[float, float]) -> float:
    return (pair[0] + pair[1]) / 2.0


def _validate_budget(budget: int) -> int:
    if int(budget) != budget or int(budget) <= 0:
        raise ValueError("budget must be a positive integer")
    return int(budget)


def _validate_max_candidate_count(max_candidate_count: int) -> int:
    if int(max_candidate_count) != max_candidate_count or int(max_candidate_count) <= 0:
        raise ValueError("max_candidate_count must be a positive integer")
    max_candidate_count = int(max_candidate_count)
    if max_candidate_count > DEFAULT_MAX_CANDIDATE_COUNT:
        raise ValueError(f"max_candidate_count must be <= frozen cap {DEFAULT_MAX_CANDIDATE_COUNT}")
    return max_candidate_count


def _validate_scores_complete(
    candidate_ids: Sequence[str],
    scores_by_id: Mapping[str, Sequence[float]],
    *,
    label: str,
) -> dict[str, tuple[float, float]]:
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in scores_by_id]
    if missing:
        raise ValueError(f"{label} scores missing candidate ids: {missing[:3]}")
    return {candidate_id: _finite_pair(scores_by_id[candidate_id], label=label) for candidate_id in candidate_ids}


def _rank_key(candidate_id: str, score: tuple[float, float]) -> tuple[float, float, str]:
    return (max(score), _mean(score), candidate_id)


def _finite_proposal_scores_complete(
    candidate_ids: Sequence[str],
    proposal_scores_by_id: Mapping[str, float],
) -> dict[str, float]:
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in proposal_scores_by_id]
    if missing:
        raise ValueError(f"proposal scores missing candidate ids: {missing[:3]}")
    scores: dict[str, float] = {}
    for candidate_id in candidate_ids:
        value = float(proposal_scores_by_id[candidate_id])
        if not math.isfinite(value):
            raise ValueError("proposal scores must be finite")
        scores[candidate_id] = value
    return scores


def _greedy_select(
    bank: Any,
    ranked_ids: Sequence[str],
    *,
    budget: int,
) -> tuple[list[int], int]:
    selected_indices: list[int] = []
    selected_resources: dict[int, int] = {}
    conflict_rejected_count = 0
    for candidate_id in ranked_ids:
        index = bank.index_by_id[candidate_id]
        if any(selected_resources.get(resource, 0) > 0 for resource in bank.resource_ids[index]):
            conflict_rejected_count += 1
            continue
        selected_indices.append(index)
        for resource in bank.resource_ids[index]:
            selected_resources[resource] = selected_resources.get(resource, 0) + 1
        if len(selected_indices) == budget:
            break
    return selected_indices, conflict_rejected_count


def _score_payload(score: tuple[float, float]) -> dict[str, Any]:
    return {
        "folds": [float(score[0]), float(score[1])],
        "max": float(max(score)),
        "mean": float(_mean(score)),
    }


def _fold_score_sums(selected_ids: Sequence[str], scores: Mapping[str, tuple[float, float]]) -> tuple[float, float]:
    return (
        sum(scores[candidate_id][0] for candidate_id in selected_ids),
        sum(scores[candidate_id][1] for candidate_id in selected_ids),
    )


def _separable_upper_bound(selected_ids: Sequence[str], scores: Mapping[str, tuple[float, float]]) -> float:
    return sum(max(scores[candidate_id]) for candidate_id in selected_ids)


def _row_partition_conflicts_only(bank: Any) -> bool:
    row_by_index = {
        index: (candidate.coord_a[0], candidate.coord_a[1]) for index, candidate in enumerate(bank.candidates)
    }
    for candidate_indices in bank.resource_to_candidate_indices.values():
        rows = {row_by_index[index] for index in candidate_indices}
        if len(rows) > 1:
            return False
    return True


def _rank_row_payload(candidate_id: str, score: tuple[float, float]) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "rank_key": list(_rank_key(candidate_id, score)),
        "anchor": _score_payload(score),
        "anchor_both_strictly_negative": score[0] < 0.0 and score[1] < 0.0,
    }


def build_cold_start_base(
    candidates: Sequence[TransportCandidate],
    *,
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    proposal_scores_by_id: Mapping[str, float],
    budget: int = DEFAULT_BUDGET,
    max_candidate_count: int = DEFAULT_MAX_CANDIDATE_COUNT,
    tolerance: float = RSE_TOLERANCE,
    inherited_base_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build an exact-budget cold-start base from bounded anchor proposals.

    The selector is deterministic and intentionally hard-fails when the bounded
    proposal bank cannot fill ``budget`` with strictly two-fold improving,
    conflict-free transports.  This keeps failed cold starts auditable instead
    of silently falling back to inherited historical candidates.
    """

    budget = _validate_budget(budget)
    max_candidate_count = _validate_max_candidate_count(max_candidate_count)
    if budget > max_candidate_count:
        raise ValueError("budget must be <= max_candidate_count")
    tolerance = float(tolerance)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")

    bank = build_candidate_bank(candidates)
    candidate_ids = list(bank.ids)
    if len(candidate_ids) > max_candidate_count:
        raise ValueError(
            f"cold-start candidate bank exceeds max_candidate_count {max_candidate_count}: {len(candidate_ids)}"
        )
    if len(candidate_ids) < budget:
        raise ValueError(f"cold-start base could not fill exact budget {budget}: only {len(candidate_ids)} candidates")
    scores = _validate_scores_complete(candidate_ids, anchor_scores_by_id, label="anchor")
    proposal_scores = _finite_proposal_scores_complete(candidate_ids, proposal_scores_by_id)
    candidate_by_id = {candidate.id: candidate for candidate in bank.candidates}

    safe_ranked_ids = [
        candidate_id
        for candidate_id in sorted(candidate_ids, key=lambda item: _rank_key(item, scores[item]))
        if scores[candidate_id][0] < -tolerance and scores[candidate_id][1] < -tolerance
    ]
    unconstrained_rank_prefix = safe_ranked_ids[:budget]
    proposal_ranked_ids = sorted(candidate_ids, key=lambda item: (proposal_scores[item], item))
    safe_proposal_ranked_ids = sorted(safe_ranked_ids, key=lambda item: (proposal_scores[item], item))

    selected_indices, conflict_rejected_count = _greedy_select(bank, safe_ranked_ids, budget=budget)
    unsafe_rejected_count = len(candidate_ids) - len(safe_ranked_ids)

    if len(selected_indices) != budget:
        raise ValueError(
            f"cold-start base could not fill exact budget {budget}: selected {len(selected_indices)} "
            f"from {len(safe_ranked_ids)} strict two-fold safe candidates"
        )

    proposal_safe_control_indices, proposal_safe_control_conflict_rejected_count = _greedy_select(
        bank,
        safe_proposal_ranked_ids,
        budget=budget,
    )
    if len(proposal_safe_control_indices) != budget:
        raise ValueError(
            f"proposal_score_greedy_safe control could not fill exact budget {budget}: "
            f"selected {len(proposal_safe_control_indices)} from {len(safe_ranked_ids)} strict two-fold safe candidates"
        )
    proposal_safe_control_ids = [bank.ids[index] for index in proposal_safe_control_indices]
    base_indices_from_ids(bank, proposal_safe_control_ids)

    proposal_all_indices, proposal_all_conflict_rejected_count = _greedy_select(
        bank,
        proposal_ranked_ids,
        budget=budget,
    )
    proposal_all_ids = [bank.ids[index] for index in proposal_all_indices]
    proposal_all_replayable = len(proposal_all_ids) == budget

    selected_ids = [bank.ids[index] for index in selected_indices]
    # Reuse the shared validator so row/coordinate/conflict semantics stay in
    # lockstep with RSE/ASRE.
    base_indices_from_ids(bank, selected_ids)
    selected_candidate_dicts = [candidate_by_id[candidate_id].to_dict() for candidate_id in selected_ids]
    selected_rank_rows = {
        candidate_id: _rank_row_payload(candidate_id, scores[candidate_id]) for candidate_id in selected_ids
    }
    selected_fold_score_sums = _fold_score_sums(selected_ids, scores)
    robust_set_surrogate = max(selected_fold_score_sums)
    separable_upper_bound = _separable_upper_bound(selected_ids, scores)
    bound_verified = robust_set_surrogate <= separable_upper_bound + 1e-15
    row_partition_conflicts_only = _row_partition_conflicts_only(bank)

    inherited_ids = [str(item) for item in inherited_base_ids] if inherited_base_ids is not None else None
    inherited_overlap_ids = [] if inherited_ids is None else [candidate_id for candidate_id in inherited_ids if candidate_id in bank.index_by_id]

    receipt = {
        "protocol": PROTOCOL,
        "stage": "cold_start_base",
        "policy": STAGE1_POLICY,
        "budget": budget,
        "max_candidate_count": max_candidate_count,
        "candidate_count_within_cap": len(candidate_ids) <= max_candidate_count,
        "tolerance": tolerance,
        "candidate_count": len(candidate_ids),
        "safe_candidate_count": len(safe_ranked_ids),
        "selected_count": len(selected_ids),
        "fold_score_sums": [float(selected_fold_score_sums[0]), float(selected_fold_score_sums[1])],
        "robust_set_surrogate": float(robust_set_surrogate),
        "separable_upper_bound": float(separable_upper_bound),
        "bound_verified": bool(bound_verified),
        "row_partition_conflicts_only": row_partition_conflicts_only,
        "partition_matroid_claim_basis": (
            "operational candidate resource partition only: every shared row/coordinate/conflict resource "
            "is contained within one module-row; not a claim for arbitrary conflict systems"
        ),
        "partition_matroid_optimality_claimed": row_partition_conflicts_only,
        "candidate_ids_sha256": json_sha256(candidate_ids),
        "candidate_payload_sha256": json_sha256([candidate.to_dict() for candidate in bank.candidates]),
        "anchor_scores_sha256": json_sha256({candidate_id: list(scores[candidate_id]) for candidate_id in candidate_ids}),
        "proposal_scores_sha256": json_sha256({candidate_id: proposal_scores[candidate_id] for candidate_id in candidate_ids}),
        "unconstrained_rank_prefix_sha256": json_sha256(unconstrained_rank_prefix),
        "proposal_score_greedy_safe_ids_sha256": json_sha256(proposal_safe_control_ids),
        "proposal_score_greedy_all_candidate_ids_sha256": json_sha256(proposal_all_ids),
        "selected_ids_sha256": json_sha256(selected_ids),
        "selected_candidates_sha256": json_sha256(selected_candidate_dicts),
        "inherited_base_ids_sha256": None if inherited_ids is None else json_sha256(inherited_ids),
        "inherited_overlap_ids_sha256": None if inherited_ids is None else json_sha256(inherited_overlap_ids),
    }
    return {
        "protocol": PROTOCOL,
        "stage": "cold_start_base",
        "policy": STAGE1_POLICY,
        "budget": budget,
        "max_candidate_count": max_candidate_count,
        "tolerance": tolerance,
        "selected_ids": selected_ids,
        "selected_candidates": selected_candidate_dicts,
        "selected_rank_rows": selected_rank_rows,
        "controls": {
            "proposal_score_greedy_safe": {
                "transport_ids": proposal_safe_control_ids,
                "count": len(proposal_safe_control_ids),
                "conflict_rejected_count": proposal_safe_control_conflict_rejected_count,
                "replayable": True,
                "rank": (
                    "(proposal_score, id) over strict two-fold-safe candidates "
                    "with row/coordinate/conflict greedy feasibility"
                ),
            },
            "inherited_base_ids": inherited_ids,
            "inherited_external_control": inherited_ids is not None,
            "inherited_overlap_ids": inherited_overlap_ids if inherited_ids is not None else None,
            "inherited_overlap_count": None if inherited_ids is None else len(inherited_overlap_ids),
        },
        "diagnostics": {
            "unconstrained_rank_prefix": unconstrained_rank_prefix,
            "unconstrained_rank_prefix_count": len(unconstrained_rank_prefix),
            "unconstrained_rank_prefix_replayable": False,
            "unconstrained_rank_prefix_note": (
                "rank-only diagnostic; may contain row/coordinate/conflict collisions and must not be replayed"
            ),
            "proposal_score_greedy_all_candidates": {
                "transport_ids": proposal_all_ids,
                "count": len(proposal_all_ids),
                "conflict_rejected_count": proposal_all_conflict_rejected_count,
                "replayable": proposal_all_replayable,
                "safe_matched": False,
                "note": (
                    "diagnostic only; ranks all candidates by proposal_score and may include transports "
                    "that fail strict two-fold anchor safety, so it is not a primary component control"
                ),
            },
            "candidate_count": len(candidate_ids),
            "max_candidate_count": max_candidate_count,
            "candidate_count_within_cap": len(candidate_ids) <= max_candidate_count,
            "budget_within_cap": budget <= max_candidate_count,
            "safe_candidate_count": len(safe_ranked_ids),
            "unsafe_rejected_count": unsafe_rejected_count,
            "conflict_rejected_count": conflict_rejected_count,
            "proposal_score_greedy_safe_conflict_rejected_count": proposal_safe_control_conflict_rejected_count,
            "selected_count": len(selected_ids),
            "exact_budget_satisfied": len(selected_ids) == budget,
            "row_coordinate_conflict_free": True,
            "fold_score_sums": [float(selected_fold_score_sums[0]), float(selected_fold_score_sums[1])],
            "strict_safe_fold_sums": selected_fold_score_sums[0] < 0.0 and selected_fold_score_sums[1] < 0.0,
            "robust_set_surrogate": float(robust_set_surrogate),
            "separable_upper_bound": float(separable_upper_bound),
            "bound_verified": bool(bound_verified),
            "row_partition_conflicts_only": row_partition_conflicts_only,
            "partition_matroid_optimality_claimed": row_partition_conflicts_only,
            "hard_fail_if_underfilled": True,
            "ranking_workspace_bound": len(candidate_ids),
        },
        "receipt": receipt,
    }


def run_cold_start_asre(
    candidates: Sequence[TransportCandidate],
    *,
    cold_base_ids: Sequence[str],
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    base_scores_by_id: Mapping[str, Sequence[float]],
    exact_budget: int = DEFAULT_BUDGET,
    max_candidate_count: int = DEFAULT_MAX_CANDIDATE_COUNT,
    max_exchanges: int = DEFAULT_MAX_EXCHANGES,
    tolerance: float = RSE_TOLERANCE,
    prefix_radii: Sequence[int] = PREFIX_RADII,
) -> dict[str, Any]:
    """Validate a cold-start base and run existing ASRE at the reached state."""

    exact_budget = _validate_budget(exact_budget)
    max_candidate_count = _validate_max_candidate_count(max_candidate_count)
    if exact_budget > max_candidate_count:
        raise ValueError("exact_budget must be <= max_candidate_count")
    if int(max_exchanges) != max_exchanges or int(max_exchanges) < 0:
        raise ValueError("max_exchanges must be a non-negative integer")
    if int(max_exchanges) > DEFAULT_MAX_EXCHANGES:
        raise ValueError(f"max_exchanges must be <= {DEFAULT_MAX_EXCHANGES}")
    bank = build_candidate_bank(candidates)
    if len(bank.ids) > max_candidate_count:
        raise ValueError(f"ASRE candidate bank exceeds max_candidate_count {max_candidate_count}: {len(bank.ids)}")
    canonical_base_indices = sorted(base_indices_from_ids(bank, [str(item) for item in cold_base_ids]))
    canonical_base_ids = [bank.ids[index] for index in canonical_base_indices]
    if len(canonical_base_ids) != exact_budget:
        raise ValueError(f"cold_base_ids must contain exactly {exact_budget} unique transports")
    # Complete-score validation before delegating keeps stage-2 failures local
    # and auditable.
    aligned_scores(bank, anchor_scores_by_id)
    aligned_scores(bank, base_scores_by_id)
    path = anchor_safe_reached_exchange_path(
        list(bank.candidates),
        base_ids=canonical_base_ids,
        anchor_scores_by_id=anchor_scores_by_id,
        base_scores_by_id=base_scores_by_id,
        max_exchanges=int(max_exchanges),
        tolerance=tolerance,
        prefix_radii=prefix_radii,
    )
    final_ids = [str(item) for item in path["final_transport_ids"]]
    if len(final_ids) != exact_budget or len(final_ids) != len(set(final_ids)):
        raise RuntimeError("ASRE final ids are not exact-budget unique")
    missing_final = [candidate_id for candidate_id in final_ids if candidate_id not in bank.index_by_id]
    if missing_final:
        raise RuntimeError(f"ASRE final ids escaped same bounded bank: {missing_final[:3]}")
    return {
        "protocol": PROTOCOL,
        "stage": "cold_start_asre",
        "cold_base_ids": canonical_base_ids,
        "candidate_count": len(bank.ids),
        "exact_budget": exact_budget,
        "max_candidate_count": max_candidate_count,
        "max_exchanges": int(max_exchanges),
        "asre_path": path,
        "receipt": {
            "protocol": PROTOCOL,
            "stage": "cold_start_asre",
            "exact_budget": exact_budget,
            "max_candidate_count": max_candidate_count,
            "candidate_count_within_cap": len(bank.ids) <= max_candidate_count,
            "final_exact_budget_unique": True,
            "same_bank_closure_verified": True,
            "max_exchanges": int(max_exchanges),
            "max_exchanges_within_cap": int(max_exchanges) <= DEFAULT_MAX_EXCHANGES,
            "candidate_ids_sha256": json_sha256(list(bank.ids)),
            "cold_base_ids_sha256": json_sha256(canonical_base_ids),
            "anchor_scores_sha256": json_sha256(
                {candidate_id: list(_finite_pair(anchor_scores_by_id[candidate_id], label="anchor")) for candidate_id in bank.ids}
            ),
            "base_scores_sha256": json_sha256(
                {candidate_id: list(_finite_pair(base_scores_by_id[candidate_id], label="base")) for candidate_id in bank.ids}
            ),
            "asre_final_ids_sha256": json_sha256(final_ids),
        },
    }
