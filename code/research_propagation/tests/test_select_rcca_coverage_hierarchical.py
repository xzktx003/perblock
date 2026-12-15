from __future__ import annotations

import pytest

from research_propagation.select_rcca_coverage_hierarchical import select


def _coverage() -> dict:
    return {
        "method": "coverage",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "soft_max_generate": 2,
        "hard_max_generate": 4,
        "ordered_acquisition_queue": [3, 1, 2, 0],
        "coverage_objective_trace": [
            {"block": 3, "marginal_coverage": 2.0, "marginal_gain_per_cost": 2.0},
            {"block": 1, "marginal_coverage": 1.0, "marginal_gain_per_cost": 1.0},
            {"block": 2, "marginal_coverage": 0.5, "marginal_gain_per_cost": 0.5},
            {"block": 0, "marginal_coverage": 0.1, "marginal_gain_per_cost": 0.1},
        ],
    }


def _risk() -> dict:
    return {
        "method": "risk",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [1, 0],
        "intervals": {
            "0": {"proxy_mean": 1.0, "proxy_lcb": 0.5, "proxy_ucb": 1.5, "precertificate_rejected": True},
            "1": {"proxy_mean": 2.0, "proxy_lcb": 1.5, "proxy_ucb": 2.5, "precertificate_rejected": False},
            "2": {"proxy_mean": 0.5, "proxy_lcb": 0.1, "proxy_ucb": 0.8, "precertificate_rejected": True},
            "3": {"proxy_mean": 3.0, "proxy_lcb": 2.5, "proxy_ucb": 3.5, "precertificate_rejected": False},
        },
    }


def test_risk_gate_filters_coverage_order_before_budget() -> None:
    result = select(_coverage(), _risk(), soft_budget=1, hard_budget=2)
    assert result["ordered_acquisition_queue"] == [3, 1]
    assert result["initial_exploitation_blocks"] == [3]
    assert result["reserved_exploration_blocks"] == [1]
    assert result["rcca_screened_out_blocks"] == [0, 2]
    assert result["screening"]["queue_shortfall"] == 0


def test_rejected_block_cannot_be_reintroduced_by_rcca_fallback() -> None:
    result = select(_coverage(), _risk(), soft_budget=1, hard_budget=4)
    assert result["ordered_acquisition_queue"] == [3, 1]
    assert 0 not in result["ordered_acquisition_queue"]
    assert 2 not in result["ordered_acquisition_queue"]
    assert result["screening"]["queue_shortfall"] == 2


def test_missing_explicit_risk_decision_is_rejected() -> None:
    bad = _risk()
    del bad["intervals"]["1"]["precertificate_rejected"]
    with pytest.raises(ValueError, match="explicit precertificate"):
        select(_coverage(), bad)


def test_quality_or_heldout_flags_are_not_allowed() -> None:
    bad = _coverage()
    bad["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality"):
        select(bad, _risk())
