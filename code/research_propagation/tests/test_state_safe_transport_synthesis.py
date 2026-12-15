from __future__ import annotations

import pytest

from research_propagation.root_lattice_code_transport import TransportCandidate
from research_propagation.state_safe_transport_synthesis import build_compact_transport_bank


def make_candidate(candidate_id: str, row: int, *, linear: tuple[float, float] = (0.0, 0.0)) -> TransportCandidate:
    module = "model.layers.0.self_attn.v_proj"
    group = row % 4
    coord_a = (module, row, group, group * 128 + 3)
    coord_b = (module, row, group, group * 128 + 9)
    return TransportCandidate(
        id=candidate_id,
        coord_a=coord_a,
        coord_b=coord_b,
        direction_a=1,
        direction_b=-1,
        conflict_keys=(f"row:{row}",),
        fold_linear=linear,
        fold_lowrank_features=((0.1, 0.2), (0.2, 0.1)),
    )


def candidate_set() -> list[TransportCandidate]:
    return [
        make_candidate("base_a", 0),
        make_candidate("base_b", 1),
        make_candidate("cand_a", 2, linear=(-0.8, -0.8)),
        make_candidate("cand_b", 3, linear=(-0.9, -0.1)),
        make_candidate("cand_c", 4, linear=(-0.2, -0.2)),
        make_candidate("cand_d", 5, linear=(-0.3, -0.3)),
    ]


def score_maps() -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]:
    anchor = {
        "base_a": (0.0, 0.0),
        "base_b": (0.0, 0.0),
        "cand_a": (-0.7, -0.6),
        "cand_b": (-0.2, -0.2),
        "cand_c": (-0.9, -0.9),
        "cand_d": (-0.5, -0.5),
    }
    base = {
        "base_a": (0.2, 0.2),
        "base_b": (0.1, 0.1),
        "cand_a": (-0.4, -0.4),
        "cand_b": (-0.8, -0.1),
        "cand_c": (-0.3, -0.3),
        "cand_d": (-0.4, -0.4),
    }
    return anchor, base


def build(**kwargs):
    anchor, base = score_maps()
    return build_compact_transport_bank(
        candidate_set(),
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
        base_ids=["base_a", "base_b"],
        top_h=kwargs.pop("top_h", 2),
        **kwargs,
    )


def test_reached_first_rank_keeps_base_then_top_h() -> None:
    result = build(policy="reached_first")
    assert result["base_ids"] == ["base_a", "base_b"]
    # cand_a/cand_d tie on base and anchor; id breaks.
    assert result["selected_nonbase_ids"] == ["cand_a", "cand_d"]
    assert result["compact_ids"] == ["base_a", "base_b", "cand_a", "cand_d"]
    assert result["diagnostics"]["size_bound_satisfied"] is True
    assert result["receipt"]["compact_count"] == 4
    assert set(result["selected_rank_rows"]) == {"cand_a", "cand_d"}
    assert "rank_rows" not in result


def test_anchor_first_control_changes_order() -> None:
    result = build(policy="anchor_first", top_h=3)
    assert result["selected_nonbase_ids"] == ["cand_c", "cand_a", "cand_d"]


def test_base_mean_and_proposal_controls() -> None:
    base_mean = build(policy="base_mean", top_h=2)
    assert base_mean["selected_nonbase_ids"] == ["cand_b", "cand_a"]
    proposal = build(policy="proposal", top_h=2)
    assert proposal["selected_nonbase_ids"] == ["cand_a", "cand_d"]
    proposal_with_map = build(
        policy="proposal",
        top_h=2,
        proposal_scores_by_id={
            "base_a": 0.0,
            "base_b": 0.0,
            "cand_a": 3.0,
            "cand_b": 2.0,
            "cand_c": 1.0,
            "cand_d": -1.0,
        },
    )
    assert proposal_with_map["selected_nonbase_ids"] == ["cand_d", "cand_c"]


def test_missing_score_rejected() -> None:
    anchor, base = score_maps()
    del anchor["cand_d"]
    with pytest.raises(ValueError, match="anchor scores missing"):
        build_compact_transport_bank(
            candidate_set(),
            anchor_scores_by_id=anchor,
            base_scores_by_id=base,
            base_ids=["base_a", "base_b"],
            top_h=2,
        )


def test_base_retained_even_when_top_h_zero_and_size_bound() -> None:
    result = build(top_h=0)
    assert result["selected_nonbase_ids"] == []
    assert result["compact_ids"] == ["base_a", "base_b"]
    assert len(result["compact_ids"]) <= len(result["base_ids"]) + 0
    assert result["selected_rank_rows"] == {}
    assert result["receipt"]["ranking_workspace_bound"] == 0


def test_tie_breaks_by_id_and_input_order_invariant() -> None:
    anchor, base = score_maps()
    forward = build_compact_transport_bank(
        candidate_set(),
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
        base_ids=["base_a", "base_b"],
        top_h=4,
    )
    reverse = build_compact_transport_bank(
        list(reversed(candidate_set())),
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
        base_ids=["base_a", "base_b"],
        top_h=4,
    )
    assert forward["selected_nonbase_ids"] == ["cand_a", "cand_d", "cand_c", "cand_b"]
    assert reverse["compact_ids"] == forward["compact_ids"]
    assert reverse["receipt"] == forward["receipt"]


def test_duplicate_identical_candidate_deduped_and_conflicting_duplicate_rejected() -> None:
    anchor, base = score_maps()
    duplicated = [*candidate_set(), make_candidate("cand_a", 2, linear=(-0.8, -0.8))]
    result = build_compact_transport_bank(
        duplicated,
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
        base_ids=["base_a", "base_b"],
        top_h=10,
    )
    assert result["diagnostics"]["candidate_count"] == 6
    conflicting = [*candidate_set(), make_candidate("cand_a", 99, linear=(-0.8, -0.8))]
    with pytest.raises(ValueError, match="duplicate candidate id"):
        build_compact_transport_bank(
            conflicting,
            anchor_scores_by_id=anchor,
            base_scores_by_id=base,
            base_ids=["base_a", "base_b"],
            top_h=2,
        )


def test_large_synthetic_set_returns_only_selected_diagnostics() -> None:
    candidates = [make_candidate("base_a", 0)]
    anchor: dict[str, tuple[float, float]] = {"base_a": (0.0, 0.0)}
    base: dict[str, tuple[float, float]] = {"base_a": (0.0, 0.0)}
    for index in range(200):
        candidate_id = f"cand_{index:03d}"
        candidates.append(make_candidate(candidate_id, index + 1))
        value = -float(index + 1)
        anchor[candidate_id] = (value / 2.0, value / 3.0)
        base[candidate_id] = (value, value - 0.25)
    result = build_compact_transport_bank(
        candidates,
        anchor_scores_by_id=anchor,
        base_scores_by_id=base,
        base_ids=["base_a"],
        top_h=7,
    )
    assert "rank_rows" not in result
    assert len(result["selected_rank_rows"]) == 7
    assert result["diagnostics"]["selected_rank_row_count"] == 7
    assert result["diagnostics"]["ranking_workspace_bound"] == 7
    assert result["receipt"]["ranking_workspace_bound"] == 7
    assert result["receipt"]["ranking_workspace_peak_entries"] == 7
    assert len(result["compact_ids"]) == 8
    assert result["selected_nonbase_ids"][0] == "cand_199"


def test_invalid_base_or_policy_rejected() -> None:
    anchor, base = score_maps()
    with pytest.raises(ValueError, match="base id not present"):
        build_compact_transport_bank(
            candidate_set(),
            anchor_scores_by_id=anchor,
            base_scores_by_id=base,
            base_ids=["missing"],
            top_h=2,
        )
    with pytest.raises(ValueError, match="policy must be"):
        build_compact_transport_bank(
            candidate_set(),
            anchor_scores_by_id=anchor,
            base_scores_by_id=base,
            base_ids=["base_a", "base_b"],
            top_h=2,
            policy="nope",
        )
