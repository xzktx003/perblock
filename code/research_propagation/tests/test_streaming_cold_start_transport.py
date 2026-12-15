from __future__ import annotations

import pytest

from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.streaming_cold_start_transport import (
    PROTOCOL,
    build_cold_start_base,
    run_cold_start_asre,
)


def candidate(
    candidate_id: str,
    row: int,
    *,
    cols: tuple[int, int] | None = None,
    conflict: str | None = None,
) -> TransportCandidate:
    if cols is None:
        cols = (row * 4, row * 4 + 1)
    conflicts = [f"candidate:{candidate_id}"]
    if conflict is not None:
        conflicts.append(conflict)
    return TransportCandidate(
        id=candidate_id,
        coord_a=("m", row, 0, cols[0]),
        coord_b=("m", row, 0, cols[1]),
        direction_a=1,
        direction_b=-1,
        conflict_keys=tuple(conflicts),
        fold_linear=(0.0, 0.0),
        fold_lowrank_features=((0.1,), (0.1,)),
    )


def pool() -> list[TransportCandidate]:
    return [
        candidate("a", 0),
        candidate("b", 1),
        candidate("c", 2),
        candidate("d", 3),
        candidate("e", 4),
    ]


def anchor_scores() -> dict[str, tuple[float, float]]:
    return {
        "a": (-0.5, -0.5),
        "b": (-0.7, -0.2),
        "c": (-0.3, -0.3),
        "d": (0.1, -1.0),
        "e": (-0.4, -0.4),
    }


def proposal_scores() -> dict[str, float]:
    return {"a": 4.0, "b": 0.0, "c": 3.0, "d": 2.0, "e": 1.0}


def test_builds_exact_base_by_robust_two_fold_anchor_rank() -> None:
    result = build_cold_start_base(
        pool(),
        anchor_scores_by_id=anchor_scores(),
        proposal_scores_by_id=proposal_scores(),
        budget=3,
    )
    assert result["protocol"] == PROTOCOL
    # Robust rank: lowest worst fold, then lowest mean, then id.
    assert result["selected_ids"] == ["a", "e", "c"]
    assert result["diagnostics"]["unconstrained_rank_prefix"] == ["a", "e", "c"]
    assert result["diagnostics"]["unconstrained_rank_prefix_replayable"] is False
    assert result["controls"]["proposal_score_greedy_safe"]["transport_ids"] == ["b", "e", "c"]
    assert result["controls"]["proposal_score_greedy_safe"]["replayable"] is True
    assert result["diagnostics"]["proposal_score_greedy_all_candidates"]["transport_ids"] == ["b", "e", "d"]
    assert result["diagnostics"]["proposal_score_greedy_all_candidates"]["safe_matched"] is False
    assert result["diagnostics"]["candidate_count_within_cap"] is True
    assert result["diagnostics"]["exact_budget_satisfied"] is True
    assert result["diagnostics"]["fold_score_sums"] == pytest.approx([-1.2, -1.2])
    assert result["diagnostics"]["robust_set_surrogate"] == pytest.approx(-1.2)
    assert result["diagnostics"]["separable_upper_bound"] == pytest.approx(-1.2)
    assert result["diagnostics"]["bound_verified"] is True
    assert result["diagnostics"]["row_partition_conflicts_only"] is True
    assert result["diagnostics"]["partition_matroid_optimality_claimed"] is True
    assert "operational candidate resource partition only" in result["receipt"]["partition_matroid_claim_basis"]
    assert result["diagnostics"]["safe_candidate_count"] == 4
    assert result["diagnostics"]["unsafe_rejected_count"] == 1
    assert set(result["selected_rank_rows"]) == {"a", "e", "c"}
    assert result["receipt"]["selected_count"] == 3


def test_conflicts_are_skipped_after_rank_and_controls_remain_comparable() -> None:
    candidates = [
        candidate("best", 0),
        candidate("conflicts-with-best", 0, cols=(10, 11)),
        candidate("next", 1),
        candidate("last", 2),
    ]
    scores = {
        "best": (-1.0, -1.0),
        "conflicts-with-best": (-0.9, -0.9),
        "next": (-0.8, -0.8),
        "last": (-0.7, -0.7),
    }
    result = build_cold_start_base(
        candidates,
        anchor_scores_by_id=scores,
        proposal_scores_by_id={
            "best": 0.0,
            "conflicts-with-best": -1.0,
            "next": 1.0,
            "last": 2.0,
        },
        budget=3,
        inherited_base_ids=["old_pex_a", "best", "old_pex_b"],
    )
    assert result["diagnostics"]["unconstrained_rank_prefix"] == ["best", "conflicts-with-best", "next"]
    assert result["selected_ids"] == ["best", "next", "last"]
    assert result["diagnostics"]["conflict_rejected_count"] == 1
    assert result["controls"]["proposal_score_greedy_safe"]["transport_ids"] == ["conflicts-with-best", "next", "last"]
    assert result["controls"]["proposal_score_greedy_safe"]["conflict_rejected_count"] == 1
    assert result["controls"]["inherited_external_control"] is True
    assert result["controls"]["inherited_overlap_ids"] == ["best"]
    assert result["controls"]["inherited_overlap_count"] == 1


def test_cross_row_explicit_conflict_disables_partition_optimality_claim() -> None:
    candidates = [
        candidate("cross_a", 0, conflict="x"),
        candidate("cross_b", 1, conflict="x"),
        candidate("chosen_a", 2),
        candidate("chosen_b", 3),
    ]
    scores = {
        "cross_a": (-0.1, -0.1),
        "cross_b": (-0.2, -0.2),
        "chosen_a": (-2.0, -2.0),
        "chosen_b": (-1.0, -1.0),
    }
    result = build_cold_start_base(
        candidates,
        anchor_scores_by_id=scores,
        proposal_scores_by_id={candidate.id: float(index) for index, candidate in enumerate(candidates)},
        budget=2,
    )
    assert result["selected_ids"] == ["chosen_a", "chosen_b"]
    assert result["diagnostics"]["row_partition_conflicts_only"] is False
    assert result["diagnostics"]["partition_matroid_optimality_claimed"] is False


def test_hard_fails_when_bounded_bank_cannot_fill_budget() -> None:
    candidates = [candidate("safe", 0), candidate("unsafe", 1)]
    scores = {"safe": (-1.0, -1.0), "unsafe": (0.0, -1.0)}
    with pytest.raises(ValueError, match="could not fill exact budget 2"):
        build_cold_start_base(
            candidates,
            anchor_scores_by_id=scores,
            proposal_scores_by_id={"safe": 0.0, "unsafe": 1.0},
            budget=2,
        )


def test_proposal_score_safe_control_hard_fails_when_not_replayable_to_budget() -> None:
    candidates = [
        candidate("wide_blocker", 0, conflict="shared"),
        candidate("row_conflict", 0, cols=(9, 10)),
        candidate("key_conflict", 1, conflict="shared"),
        candidate("free", 2),
    ]
    scores = {
        "wide_blocker": (-0.1, -0.1),
        "row_conflict": (-4.0, -4.0),
        "key_conflict": (-3.0, -3.0),
        "free": (-2.0, -2.0),
    }
    with pytest.raises(ValueError, match="proposal_score_greedy_safe control could not fill exact budget 3"):
        build_cold_start_base(
            candidates,
            anchor_scores_by_id=scores,
            proposal_scores_by_id={
                "wide_blocker": 0.0,
                "row_conflict": 1.0,
                "key_conflict": 2.0,
                "free": 3.0,
            },
            budget=3,
        )


def test_rejects_candidate_bank_over_512_default_cap() -> None:
    candidates = [candidate(f"c{i:03d}", i) for i in range(513)]
    scores = {item.id: (-1.0, -1.0) for item in candidates}
    proposal = {item.id: float(i) for i, item in enumerate(candidates)}
    with pytest.raises(ValueError, match="exceeds max_candidate_count 512"):
        build_cold_start_base(
            candidates,
            anchor_scores_by_id=scores,
            proposal_scores_by_id=proposal,
            budget=128,
        )


def test_rejects_explicit_cap_above_frozen_512_for_build_and_asre() -> None:
    candidates = [candidate("base0", 0), candidate("base1", 1)]
    scores = {item.id: (-1.0, -1.0) for item in candidates}
    proposal = {item.id: float(index) for index, item in enumerate(candidates)}
    with pytest.raises(ValueError, match="max_candidate_count must be <= frozen cap 512"):
        build_cold_start_base(
            candidates,
            anchor_scores_by_id=scores,
            proposal_scores_by_id=proposal,
            budget=2,
            max_candidate_count=513,
        )
    with pytest.raises(ValueError, match="max_candidate_count must be <= frozen cap 512"):
        run_cold_start_asre(
            candidates,
            cold_base_ids=["base0", "base1"],
            anchor_scores_by_id=scores,
            base_scores_by_id=scores,
            exact_budget=2,
            max_candidate_count=513,
        )


def test_missing_or_nonfinite_scores_are_rejected() -> None:
    scores = anchor_scores()
    del scores["e"]
    with pytest.raises(ValueError, match="anchor scores missing"):
        build_cold_start_base(
            pool(),
            anchor_scores_by_id=scores,
            proposal_scores_by_id=proposal_scores(),
            budget=3,
        )

    bad = anchor_scores()
    bad["e"] = (float("nan"), -1.0)
    with pytest.raises(ValueError, match="anchor scores must be finite"):
        build_cold_start_base(
            pool(),
            anchor_scores_by_id=bad,
            proposal_scores_by_id=proposal_scores(),
            budget=3,
        )

    bad_proposal = proposal_scores()
    bad_proposal["e"] = float("inf")
    with pytest.raises(ValueError, match="proposal scores must be finite"):
        build_cold_start_base(
            pool(),
            anchor_scores_by_id=anchor_scores(),
            proposal_scores_by_id=bad_proposal,
            budget=3,
        )


def test_input_order_invariant_receipt_and_selection() -> None:
    forward = build_cold_start_base(
        pool(),
        anchor_scores_by_id=anchor_scores(),
        proposal_scores_by_id=proposal_scores(),
        budget=3,
    )
    reverse = build_cold_start_base(
        list(reversed(pool())),
        anchor_scores_by_id=anchor_scores(),
        proposal_scores_by_id=proposal_scores(),
        budget=3,
    )
    assert reverse["selected_ids"] == forward["selected_ids"]
    assert reverse["receipt"] == forward["receipt"]


def test_tie_breaks_by_candidate_id() -> None:
    candidates = [candidate("z", 2), candidate("a", 0), candidate("m", 1)]
    scores = {item.id: (-1.0, -1.0) for item in candidates}
    result = build_cold_start_base(
        candidates,
        anchor_scores_by_id=scores,
        proposal_scores_by_id={item.id: 0.0 for item in candidates},
        budget=3,
    )
    assert result["selected_ids"] == ["a", "m", "z"]


def test_stage2_runs_existing_asre_without_reselecting_base() -> None:
    candidates = [candidate("base0", 0), candidate("base1", 1), candidate("better", 2), candidate("other", 3)]
    anchor = {
        "base0": (1.0, 1.0),
        "base1": (2.0, 2.0),
        "better": (0.0, 0.0),
        "other": (3.0, 3.0),
    }
    reached = {
        "base0": (1.0, 1.0),
        "base1": (2.0, 2.0),
        "better": (-1.0, -1.0),
        "other": (3.0, 3.0),
    }
    result = run_cold_start_asre(
        candidates,
        cold_base_ids=["base0", "base1"],
        anchor_scores_by_id=anchor,
        base_scores_by_id=reached,
        exact_budget=2,
        max_candidate_count=4,
        max_exchanges=1,
    )
    assert result["stage"] == "cold_start_asre"
    assert result["cold_base_ids"] == ["base0", "base1"]
    path = result["asre_path"]
    assert path["exchange_history"][0]["in_id"] == "better"
    assert path["prefix_selections"]["0"]["transport_ids"] == ["base0", "base1"]
    assert "better" in path["prefix_selections"]["1"]["transport_ids"]
    assert result["receipt"]["final_exact_budget_unique"] is True
    assert result["receipt"]["same_bank_closure_verified"] is True
    assert result["receipt"]["max_exchanges_within_cap"] is True


def test_stage2_pilot_grade_guards_reject_wrong_budget_cap_and_exchange_count() -> None:
    candidates = [candidate("base0", 0), candidate("base1", 1), candidate("extra", 2)]
    scores = {item.id: (0.0, 0.0) for item in candidates}
    with pytest.raises(ValueError, match="exactly 2 unique"):
        run_cold_start_asre(
            candidates,
            cold_base_ids=["base0"],
            anchor_scores_by_id=scores,
            base_scores_by_id=scores,
            exact_budget=2,
            max_candidate_count=3,
        )
    with pytest.raises(ValueError, match="max_exchanges must be <= 16"):
        run_cold_start_asre(
            candidates,
            cold_base_ids=["base0", "base1"],
            anchor_scores_by_id=scores,
            base_scores_by_id=scores,
            exact_budget=2,
            max_candidate_count=3,
            max_exchanges=17,
        )
    with pytest.raises(ValueError, match="ASRE candidate bank exceeds max_candidate_count 2"):
        run_cold_start_asre(
            candidates,
            cold_base_ids=["base0", "base1"],
            anchor_scores_by_id=scores,
            base_scores_by_id=scores,
            exact_budget=2,
            max_candidate_count=2,
        )
