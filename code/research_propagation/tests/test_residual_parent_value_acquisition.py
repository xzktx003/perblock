from __future__ import annotations

import pytest

from research_propagation.residual_parent_value_acquisition import (
    build_acquisition_report,
    residual_parent_value_scores,
)


def test_residual_parent_value_subtracts_only_positive_cheap_gain() -> None:
    scores = residual_parent_value_scores({0: 3.0, 1: 2.0, 2: 1.0}, {0: 1.5, 1: -4.0, 2: 8.0})

    assert scores == {0: 1.5, 1: 2.0, 2: 0.0}


def test_residual_parent_value_rejects_nonfinite_and_misaligned_inputs() -> None:
    with pytest.raises(ValueError, match="block sets must match"):
        residual_parent_value_scores({0: 1.0}, {1: 1.0})
    with pytest.raises(ValueError, match="finite"):
        residual_parent_value_scores({0: float("nan")}, {0: 0.0})
    with pytest.raises(ValueError, match="nonnegative"):
        residual_parent_value_scores({0: -1.0}, {0: 0.0})


def test_report_uses_frozen_candidates_and_deterministic_ties() -> None:
    probe = {
        "selected_blocks": [1, 0],
        "summary": [
            {
                "block": 0,
                "repair_upper_bound_mean": 2.0,
                "acquisition_score": 0.2,
                "reconstruction_norm_mean": 0.3,
            },
            {
                "block": 1,
                "repair_upper_bound_mean": 2.0,
                "acquisition_score": 0.1,
                "reconstruction_norm_mean": 0.3,
            },
            {
                "block": 2,
                "repair_upper_bound_mean": 5.0,
                "acquisition_score": 0.4,
                "reconstruction_norm_mean": 0.5,
            },
        ],
    }
    repair = {
        "scores": {
            "joint": [
                {"block": 0, "task_predicted_gain": 0.0},
                {"block": 1, "task_predicted_gain": 0.0},
                {"block": 2, "task_predicted_gain": 99.0},
            ]
        }
    }
    oracle = {"oracle_gains": {"0": 1.0, "1": 2.0, "2": 9.0}}

    report = build_acquisition_report(probe, repair, oracle, {"accepted_blocks": [1]}, budgets=[1])

    assert report["candidate_universe"] == [0, 1]
    assert report["budgets"]["1"]["residual_parent_value"]["selected_blocks"] == [0]
    assert report["budgets"]["1"]["RIUB"]["selected_blocks"] == [2]
    assert report["budgets"]["1"]["local_error"]["selected_blocks"] == [2]
    assert report["budgets"]["1"]["residual_parent_value"]["captured_historical_accepts"] == 0
