from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_anchor_calibrated_fs_cba import build_certificate  # noqa: E402


def _selector() -> dict:
    return {
        "method": "test-train-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [5, 2, 3],
        "intervals": {
            "5": {"proxy_mean": 10.0, "proxy_ucb": 11.0},
            "2": {"proxy_mean": 2.0, "proxy_ucb": 2.5},
            "3": {"proxy_mean": -1.0, "proxy_ucb": -0.5},
        },
    }


def _validation(gain: float = 0.02, *, dataset: str = "wikitext:validation") -> dict:
    return {
        "dataset": dataset,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "materialized_candidate_model": "cache/combined",
        "audit": {
            "deployable_candidate_training_steps": 0,
            "materialized_blocks": [5],
        },
        "records": [
            {"segment": 0, "blocks": [{"block": 5, "nll_gain": gain}]},
            {"segment": 1, "blocks": [{"block": 5, "nll_gain": gain}]},
            {"segment": 2, "blocks": [{"block": 5, "nll_gain": gain}]},
            {"segment": 3, "blocks": [{"block": 5, "nll_gain": gain}]},
        ],
    }


def test_anchor_calibration_needs_no_train_exact_probe() -> None:
    payload = build_certificate(
        _selector(),
        _validation(),
        observed_blocks=[5],
        cost_per_candidate_seconds=20.0,
        max_relative_ppl_degradation=0.01,
    )
    assert payload["exact_train_candidate_probe_used"] is False
    assert payload["accepted_blocks"] == [5]
    assert payload["certificate"]["stop"] is True
    assert payload["certificate"]["calibration_source"] == "validation_anchor_foldwise_proxy_to_nll_affine_fit"
    assert payload["validation_cache_checkpoint_written"] is True
    assert payload["cost_model"]["charged_validation_preparation_seconds"] == 20.0
    json.dumps(payload)


def test_anchor_calibration_requires_queue_prefix_and_validation_split() -> None:
    with pytest.raises(ValueError, match="prefix"):
        build_certificate(_selector(), _validation(), observed_blocks=[2])
    with pytest.raises(ValueError, match="validation split"):
        build_certificate(_selector(), _validation(dataset="wikitext:test"), observed_blocks=[5])


def test_anchor_calibration_rejects_nonpositive_anchor() -> None:
    payload = build_certificate(
        _selector(),
        _validation(gain=-0.01),
        observed_blocks=[5],
        cost_per_candidate_seconds=20.0,
    )
    assert payload["accepted_blocks"] == []
    assert payload["certificate"]["stop"] is False


def test_conservative_gate_does_not_treat_negative_mean_as_zero_upper_bound() -> None:
    selector = _selector()
    selector["intervals"]["3"]["proxy_ucb"] = 4.0
    signed = build_certificate(
        selector,
        _validation(),
        observed_blocks=[5],
        cost_per_candidate_seconds=20.0,
        proxy_gate_mode="signed_mean",
    )
    conservative = build_certificate(
        selector,
        _validation(),
        observed_blocks=[5],
        cost_per_candidate_seconds=20.0,
        proxy_gate_mode="conservative_ucb",
    )
    signed_bound = signed["remaining_block_bounds"][-1]
    conservative_bound = conservative["remaining_block_bounds"][-1]
    assert signed_bound["signed_proxy_gate_applied"] is True
    assert signed_bound["proxy_upper_for_benefit"] == 0.0
    assert conservative_bound["signed_proxy_gate_applied"] is False
    assert conservative_bound["proxy_upper_for_benefit"] == 4.0
    assert conservative["certificate"]["signed_gate_is_assumption_conditional"] is False


def test_fixed_cross_fold_calibration_keeps_calibration_and_decision_separate() -> None:
    validation = _validation()
    for fold, record in enumerate(validation["records"]):
        record["blocks"][0]["fold"] = fold
        # Safety diagnostics must be read from the decision folds only.  Put a
        # deliberately failing value in calibration folds to catch accidental
        # reuse of the full validation table.
        record["blocks"][0]["margin_violation_regression"] = 0.99 if fold < 2 else 0.0
    payload = build_certificate(
        _selector(),
        validation,
        observed_blocks=[5],
        calibration_folds=[0, 1],
        decision_folds=[2, 3],
        cost_per_candidate_seconds=20.0,
    )
    assert payload["calibration_mode"] == "fixed_cross_fold"
    assert payload["certificate"]["calibration_folds"] == [0, 1]
    assert payload["certificate"]["decision_folds"] == [2, 3]
    assert payload["observed_summaries"][0]["fold_count"] == 2
    assert payload["observed_summaries"][0]["optional_safety_regression"] == 0.0


def test_fixed_cross_fold_calibration_rejects_missing_fold_budget() -> None:
    validation = _validation()
    validation["records"] = validation["records"][:2]
    for fold, record in enumerate(validation["records"]):
        record["blocks"][0]["fold"] = fold
    with pytest.raises(ValueError, match="lacks calibration or decision"):
        build_certificate(
            _selector(),
            validation,
            observed_blocks=[5],
            calibration_folds=[0],
            decision_folds=[1, 2],
        )


def test_explicit_familywise_test_budget_is_auditable() -> None:
    validation = _validation()
    for fold, record in enumerate(validation["records"]):
        record["blocks"][0]["fold"] = fold
    payload = build_certificate(
        _selector(),
        validation,
        observed_blocks=[5],
        calibration_folds=[0, 1],
        decision_folds=[2, 3],
        familywise_test_budget=7,
    )
    assert payload["familywise_test_budget"] == 7
    assert payload["alpha_spending_scope"] == "explicit_test_budget"
    assert payload["certificate"]["familywise_test_budget"] == 7
    assert payload["remaining_block_bounds"][0]["familywise_test_budget"] == 7
