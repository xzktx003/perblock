from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_fs_cba_policy import build_certificate  # noqa: E402


def _selector() -> dict:
    return {
        "method": "test-train-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [5, 2, 3],
        "intervals": {
            "5": {"proxy_mean": 0.20, "proxy_ucb": 0.30},
            "2": {"proxy_mean": -0.10, "proxy_ucb": -0.05},
            "3": {"proxy_mean": -0.20, "proxy_ucb": -0.15},
        },
    }


def _validation(*, gain: float = 0.20, dataset: str = "pile:train + wikitext:validation") -> dict:
    return {
        "dataset": dataset,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "materialized_candidate_model": None,
        "records": [
            {
                "segment": 0,
                "blocks": [{"block": 5, "nll_gain": gain}],
            },
            {
                "segment": 1,
                "blocks": [{"block": 5, "nll_gain": gain}],
            },
        ],
    }


def _train_probe() -> dict:
    return {
        "dataset": "pile:train reconstruction + wikitext:train task",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "summary": [
            {"block": 5, "mean_nll_gain": 0.18, "nll_gain_standard_error": 0.01},
            {"block": 2, "mean_nll_gain": -0.10, "nll_gain_standard_error": 0.01},
            {"block": 3, "mean_nll_gain": -0.20, "nll_gain_standard_error": 0.01},
        ],
    }


def test_fs_cba_emits_validation_stop_certificate() -> None:
    payload = build_certificate(
        _selector(),
        _validation(),
        train_probe=_train_probe(),
        observed_blocks=[5],
        alpha=0.10,
        confidence_z=1.0,
        cost_per_candidate_seconds=12.0,
    )
    assert payload["selection_frozen_before_validation"] is True
    assert payload["accepted_blocks"] == [5]
    assert payload["certificate"]["stop"] is True
    assert payload["certificate"]["reason"] == "validation_acceptance_and_all_remaining_blocks_excluded"
    assert all(row["excluded_by_certificate"] for row in payload["remaining_block_bounds"])
    assert payload["certificate"]["calibration_source"] == "train_exact_probe_plus_proxy_transfer"
    json.dumps(payload)


def test_fs_cba_rejects_validation_negative_and_non_prefix() -> None:
    rejected = build_certificate(_selector(), _validation(gain=-0.1), observed_blocks=[5])
    assert rejected["accepted_blocks"] == []
    assert rejected["certificate"]["stop"] is False
    with pytest.raises(ValueError, match="prefix"):
        build_certificate(_selector(), _validation(), observed_blocks=[2])


def test_fs_cba_rejects_test_probe() -> None:
    with pytest.raises(ValueError, match="validation split"):
        build_certificate(_selector(), _validation(dataset="pile:train + wikitext:test"), observed_blocks=[5])


def test_fs_cba_reports_validation_cache_and_separates_cost_free_stop() -> None:
    validation = _validation()
    validation["materialized_candidate_model"] = "cached/combined"
    validation["audit"] = {
        "deployable_candidate_training_steps": 0,
        "materialized_blocks": [5],
    }
    payload = build_certificate(
        _selector(),
        validation,
        train_probe=_train_probe(),
        observed_blocks=[5],
        cost_per_candidate_seconds=12.0,
        max_relative_ppl_degradation=0.01,
    )
    assert payload["candidate_checkpoint_written"] is False
    assert payload["validation_cache_checkpoint_written"] is True
    assert payload["final_candidate_checkpoint_written"] is False
    assert "statistical_stop_without_cost_penalty" in payload["certificate"]
    assert "stop_depends_on_cost_penalty" in payload["certificate"]
    assert payload["cost_model"]["validation_cache_checkpoint_written"] is True
