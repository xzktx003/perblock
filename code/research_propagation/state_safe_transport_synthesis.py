"""CPU core for compact state-safe transport-bank synthesis.

DSST does not create new quantized weights or checkpoints.  This module takes
an already valid root-lattice transport universe plus two-fold anchor/base
signed scores and emits a deterministic compact bank:

    compact = all fixed base transports + top-H non-base transports.

The primary rank is reached/base first, matching ASRE's use of anchor as a
safety constraint and the applied-base/reached state as the main utility.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
from typing import Any, Mapping, Sequence

from research_propagation.reached_state_exchange import base_indices_from_ids, build_candidate_bank
from research_propagation.root_lattice_code_transport import TransportCandidate


PROTOCOL = "state_safe_transport_synthesis"
SUPPORTED_POLICIES = ("reached_first", "anchor_first", "base_mean", "proposal")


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


def _dedupe_candidates(candidates: Sequence[TransportCandidate]) -> tuple[TransportCandidate, ...]:
    by_id: dict[str, TransportCandidate] = {}
    by_payload: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        payload = candidate.to_dict()
        existing = by_payload.get(candidate.id)
        if existing is not None:
            if existing != payload:
                raise ValueError(f"duplicate candidate id with different payload: {candidate.id}")
            continue
        by_id[candidate.id] = candidate
        by_payload[candidate.id] = payload
    return tuple(by_id[candidate_id] for candidate_id in sorted(by_id))


def _validate_scores_complete(
    candidate_ids: Sequence[str],
    scores_by_id: Mapping[str, Sequence[float]],
    *,
    label: str,
) -> dict[str, tuple[float, float]]:
    result: dict[str, tuple[float, float]] = {}
    missing = [candidate_id for candidate_id in candidate_ids if candidate_id not in scores_by_id]
    if missing:
        raise ValueError(f"{label} scores missing candidate ids: {missing[:3]}")
    for candidate_id in candidate_ids:
        result[candidate_id] = _finite_pair(scores_by_id[candidate_id], label=label)
    return result


def _proposal_score(candidate: TransportCandidate, proposal_scores_by_id: Mapping[str, float] | None) -> float:
    if proposal_scores_by_id is not None:
        if candidate.id not in proposal_scores_by_id:
            raise ValueError(f"proposal scores missing candidate id: {candidate.id}")
        value = float(proposal_scores_by_id[candidate.id])
    else:
        value = max(float(item) for item in candidate.fold_linear)
    if not math.isfinite(value):
        raise ValueError("proposal scores must be finite")
    return value


def _rank_key(
    candidate: TransportCandidate,
    *,
    anchor: tuple[float, float],
    base: tuple[float, float],
    policy: str,
    proposal_scores_by_id: Mapping[str, float] | None,
) -> tuple[Any, ...]:
    if policy == "reached_first":
        return (max(base), _mean(base), max(anchor), _mean(anchor), candidate.id)
    if policy == "anchor_first":
        return (max(anchor), _mean(anchor), max(base), _mean(base), candidate.id)
    if policy == "base_mean":
        return (_mean(base), max(base), _mean(anchor), max(anchor), candidate.id)
    if policy == "proposal":
        proposal = _proposal_score(candidate, proposal_scores_by_id)
        return (proposal, max(base), _mean(base), max(anchor), _mean(anchor), candidate.id)
    raise ValueError(f"unsupported DSST policy: {policy}")


def _score_payload(pair: tuple[float, float]) -> dict[str, Any]:
    return {"folds": [float(pair[0]), float(pair[1])], "max": max(pair), "mean": _mean(pair)}


def _rank_row_payload(
    rank: tuple[Any, ...],
    candidate_id: str,
    *,
    anchor: tuple[float, float],
    base: tuple[float, float],
) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "rank_key": list(rank),
        "anchor": _score_payload(anchor),
        "base": _score_payload(base),
        "anchor_both_negative": anchor[0] < 0 and anchor[1] < 0,
        "base_both_negative": base[0] < 0 and base[1] < 0,
    }


def build_compact_transport_bank(
    candidates: Sequence[TransportCandidate],
    *,
    anchor_scores_by_id: Mapping[str, Sequence[float]],
    base_scores_by_id: Mapping[str, Sequence[float]],
    base_ids: Sequence[str],
    top_h: int,
    policy: str = "reached_first",
    proposal_scores_by_id: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build a deterministic compact candidate bank.

    Parameters
    ----------
    candidates:
        Root-lattice transport candidates.  Duplicate identical IDs are
        de-duplicated; conflicting duplicates are rejected.
    anchor_scores_by_id / base_scores_by_id:
        Complete two-fold signed scores over every deduplicated candidate.
    base_ids:
        Fixed inherited/base selection.  These are always retained.
    top_h:
        Number of non-base candidates to add to the compact bank.
    policy:
        ``reached_first`` primary rank or one of the named controls.
    proposal_scores_by_id:
        Optional scalar proposal rank for ``policy="proposal"``.  If omitted,
        the candidate's robust ``fold_linear`` value is used as the proposal
        control score.
    """

    if policy not in SUPPORTED_POLICIES:
        raise ValueError(f"policy must be one of {SUPPORTED_POLICIES}")
    if int(top_h) != top_h or int(top_h) < 0:
        raise ValueError("top_h must be a non-negative integer")
    top_h = int(top_h)
    if len(base_ids) != len(set(str(item) for item in base_ids)):
        raise ValueError("base_ids contain duplicates")

    ordered = _dedupe_candidates(candidates)
    bank = build_candidate_bank(ordered)
    base_indices = base_indices_from_ids(bank, [str(item) for item in base_ids])
    canonical_base_ids = [bank.ids[index] for index in base_indices]
    candidate_ids = list(bank.ids)
    anchor_scores = _validate_scores_complete(candidate_ids, anchor_scores_by_id, label="anchor")
    base_scores = _validate_scores_complete(candidate_ids, base_scores_by_id, label="base")
    candidate_by_id = {candidate.id: candidate for candidate in bank.candidates}
    base_set = set(canonical_base_ids)

    nonbase_count = len(candidate_ids) - len(canonical_base_ids)

    def rank_rows():
        for candidate_id in candidate_ids:
            if candidate_id in base_set:
                continue
            candidate = candidate_by_id[candidate_id]
            anchor = anchor_scores[candidate_id]
            base = base_scores[candidate_id]
            rank = _rank_key(
                candidate,
                anchor=anchor,
                base=base,
                policy=policy,
                proposal_scores_by_id=proposal_scores_by_id,
            )
            yield (rank, candidate_id)

    selected_rank_pairs = [] if top_h == 0 else heapq.nsmallest(top_h, rank_rows())
    selected_nonbase_ids = [candidate_id for _rank, candidate_id in selected_rank_pairs]
    compact_ids = [*canonical_base_ids, *selected_nonbase_ids]
    compact_candidates = [candidate_by_id[candidate_id] for candidate_id in compact_ids]

    selected_rank_rows = {
        candidate_id: _rank_row_payload(
            rank,
            candidate_id,
            anchor=anchor_scores[candidate_id],
            base=base_scores[candidate_id],
        )
        for rank, candidate_id in selected_rank_pairs
    }
    compact_candidate_dicts = [candidate.to_dict() for candidate in compact_candidates]
    ranking_workspace_bound = min(top_h, nonbase_count)
    receipt = {
        "protocol": PROTOCOL,
        "policy": policy,
        "candidate_count": len(candidate_ids),
        "base_count": len(canonical_base_ids),
        "top_h": top_h,
        "nonbase_selected_count": len(selected_nonbase_ids),
        "compact_count": len(compact_ids),
        "size_bound": len(canonical_base_ids) + top_h,
        "ranking_workspace_bound": ranking_workspace_bound,
        "ranking_workspace_peak_entries": len(selected_rank_pairs),
        "candidate_ids_sha256": json_sha256(candidate_ids),
        "base_ids_sha256": json_sha256(canonical_base_ids),
        "selected_nonbase_ids_sha256": json_sha256(selected_nonbase_ids),
        "compact_ids_sha256": json_sha256(compact_ids),
        "compact_candidates_sha256": json_sha256(compact_candidate_dicts),
        "anchor_scores_sha256": json_sha256({candidate_id: list(anchor_scores[candidate_id]) for candidate_id in candidate_ids}),
        "base_scores_sha256": json_sha256({candidate_id: list(base_scores[candidate_id]) for candidate_id in candidate_ids}),
    }
    return {
        "protocol": PROTOCOL,
        "policy": policy,
        "top_h": top_h,
        "base_ids": canonical_base_ids,
        "selected_nonbase_ids": selected_nonbase_ids,
        "compact_ids": compact_ids,
        "compact_candidates": compact_candidate_dicts,
        "selected_rank_rows": selected_rank_rows,
        "diagnostics": {
            "candidate_count": len(candidate_ids),
            "base_count": len(canonical_base_ids),
            "nonbase_count": nonbase_count,
            "compact_count": len(compact_ids),
            "selected_rank_row_count": len(selected_rank_rows),
            "ranking_workspace_bound": ranking_workspace_bound,
            "ranking_workspace_peak_entries": len(selected_rank_pairs),
            "size_bound_satisfied": len(compact_ids) <= len(canonical_base_ids) + top_h,
        },
        "receipt": receipt,
    }
