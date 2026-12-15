from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.residual_curvature_acquisition import (  # noqa: E402
    RC2AConfig,
    aggregate_block_scores,
    select_shortlist,
)


def _rows() -> list[dict[str, float | int]]:
    return [
        {
            "block": 0,
            "fold": 0,
            "first_order_gain": 0.42,
            "residual_alignment": 0.10,
            "curvature_price": 0.02,
            "uncertainty": 0.01,
        },
        {
            "block": 0,
            "fold": 1,
            "first_order_gain": 0.40,
            "residual_alignment": 0.12,
            "curvature_price": 0.03,
            "uncertainty": 0.01,
        },
        {
            "block": 1,
            "fold": 0,
            "first_order_gain": 0.80,
            "residual_alignment": 0.05,
            "curvature_price": 0.70,
            "uncertainty": 0.01,
        },
        {
            "block": 1,
            "fold": 1,
            "first_order_gain": 0.78,
            "residual_alignment": 0.04,
            "curvature_price": 0.72,
            "uncertainty": 0.01,
        },
        {
            "block": 2,
            "fold": 0,
            "first_order_gain": 0.30,
            "residual_alignment": 0.80,
            "curvature_price": 0.02,
            "uncertainty": 0.01,
        },
        {
            "block": 2,
            "fold": 1,
            "first_order_gain": 0.28,
            "residual_alignment": 0.82,
            "curvature_price": 0.02,
            "uncertainty": 0.01,
        },
    ]


def test_curvature_penalty_rejects_otherwise_high_first_order_gain() -> None:
    selected = select_shortlist(
        _rows(),
        config=RC2AConfig(residual_weight=0.30, curvature_weight=1.0, confidence_z=0.0),
        incumbent_lcb=0.33,
    )

    assert selected["shortlist_blocks"] == [2, 0]
    block1 = next(row for row in selected["all_blocks"] if row["block"] == 1)
    assert block1["first_order_gain_mean"] > 0.75
    assert block1["score_ucb"] < selected["incumbent_threshold"]
    assert block1["acquire"] is False


def test_residual_alignment_promotes_reachable_residual_block() -> None:
    selected = select_shortlist(
        _rows(),
        config=RC2AConfig(residual_weight=0.35, curvature_weight=1.0, confidence_z=0.0, max_candidates=1),
        incumbent_lcb=0.0,
    )

    assert selected["shortlist_blocks"] == [2]
    top = selected["shortlist"][0]
    assert top["residual_alignment_mean"] > 0.80
    assert top["score_lcb"] == pytest.approx(top["score_mean"])


def test_fold_aggregation_intervals_and_json_serialization_are_stable() -> None:
    rows = aggregate_block_scores(
        _rows(),
        config=RC2AConfig(residual_weight=0.0, curvature_weight=0.0, confidence_z=1.0),
    )

    block0 = next(row for row in rows if row["block"] == 0)
    assert block0["fold_count"] == 2
    assert block0["score_mean"] == pytest.approx(0.41)
    assert block0["score_standard_error"] > 0.0
    json.dumps(rows, sort_keys=True)


def test_deterministic_tie_break_uses_block_index() -> None:
    tied = [
        {"block": 4, "first_order_gain": 0.5, "residual_alignment": 0.0, "curvature_price": 0.0, "uncertainty": 0.0},
        {"block": 2, "first_order_gain": 0.5, "residual_alignment": 0.0, "curvature_price": 0.0, "uncertainty": 0.0},
    ]

    selected = select_shortlist(tied, config=RC2AConfig(confidence_z=0.0), incumbent_lcb=0.0)

    assert selected["shortlist_blocks"] == [2, 4]


def test_validation_rejects_empty_nan_and_negative_uncertainty() -> None:
    with pytest.raises(ValueError, match="at least one"):
        select_shortlist([])

    bad_nan = [{"block": 0, "first_order_gain": float("nan"), "residual_alignment": 0.0, "curvature_price": 0.0, "uncertainty": 0.0}]
    with pytest.raises(ValueError, match="first_order_gain"):
        select_shortlist(bad_nan)

    bad_uncertainty = [{"block": 0, "first_order_gain": 1.0, "residual_alignment": 0.0, "curvature_price": 0.0, "uncertainty": -0.1}]
    with pytest.raises(ValueError, match="uncertainty"):
        select_shortlist(bad_uncertainty)


def test_safe_early_stop_uses_remaining_ucb_against_incumbent_lcb() -> None:
    selected = select_shortlist(
        _rows(),
        config=RC2AConfig(residual_weight=0.30, curvature_weight=1.0, confidence_z=0.0, max_candidates=1),
        incumbent_lcb=0.43,
    )

    assert selected["shortlist_blocks"] == [2]
    assert selected["early_stop"]["stop"] is True
    assert selected["early_stop"]["reason"] == "remaining_ucb_not_above_incumbent"
    assert selected["early_stop"]["max_remaining_ucb"] <= selected["early_stop"]["threshold"]
