from __future__ import annotations

import pytest

from research_propagation.select_rcca_constrained_coverage import select


def _coverage(order: list[int] | None = None) -> dict:
    order = [3, 2, 1] if order is None else order
    return {
        "method": "coverage",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "soft_max_generate": 2,
        "hard_max_generate": 3,
        "ordered_acquisition_queue": order,
        "coverage_objective_trace": [
            {"block": block, "marginal_coverage": 10.0 - index, "marginal_gain_per_cost": 1.0}
            for index, block in enumerate(order)
        ],
    }


def _risk() -> dict:
    return {
        "method": "risk",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [3, 1, 2],
        "intervals": {
            "1": {"proxy_ucb": 9.0, "precertificate_rejected": False},
            "2": {"proxy_ucb": 1.0, "precertificate_rejected": False},
            "3": {"proxy_ucb": 10.0, "precertificate_rejected": False},
            "4": {"proxy_ucb": -1.0, "precertificate_rejected": True},
        },
    }


def test_coverage_cannot_override_risk_frontier() -> None:
    result = select(_coverage(), _risk(), soft_budget=1, hard_budget=2, risk_floor_ratio=0.90)
    assert result["ordered_acquisition_queue"] == [3, 1]
    assert result["risk_constrained_selection_trace"][0]["source"] == "coverage_within_risk_frontier"
    assert result["risk_constrained_selection_trace"][1]["source"] == "coverage_within_risk_frontier"
    assert result["risk_constrained_coverage_contract"]["risk_floor_ratio"] == 0.90


def test_risk_order_fallback_recovers_admissible_block_missing_from_coverage() -> None:
    coverage = _coverage([3, 2])
    result = select(coverage, _risk(), soft_budget=1, hard_budget=2, risk_floor_ratio=0.90)
    assert result["ordered_acquisition_queue"] == [3, 1]
    assert result["risk_constrained_selection_trace"][1]["source"] == "rcca_fallback_within_risk_frontier"


def test_floor_ratio_must_be_valid() -> None:
    with pytest.raises(ValueError, match="risk_floor_ratio"):
        select(_coverage(), _risk(), risk_floor_ratio=0.0)


def test_train_atom_map_recomputes_constrained_marginal() -> None:
    coverage = _coverage()
    coverage["coverage_atoms"] = {
        "1": {"fold=0|feature=a|sign=pos": 1.0},
        "2": {"fold=0|feature=b|sign=pos": 1.0},
        "3": {"fold=0|feature=c|sign=pos": 1.0},
    }
    coverage["coverage_atom_weights"] = {
        "fold=0|feature=a|sign=pos": 1.0,
        "fold=0|feature=b|sign=pos": 1.0,
        "fold=0|feature=c|sign=pos": 1.0,
    }
    result = select(coverage, _risk(), soft_budget=1, hard_budget=3, risk_floor_ratio=0.90)
    assert result["risk_constrained_selection_trace"][0]["coverage_marginal_source"] == "recomputed_train_atom_map"
    assert result["risk_constrained_coverage_contract"]["marginal_source"] == "recomputed_train_atom_map"
    assert result["risk_constrained_selection_trace"][0]["coverage_marginal"] == 1.0


def test_quality_flags_are_rejected() -> None:
    bad = _coverage()
    bad["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality"):
        select(bad, _risk())
