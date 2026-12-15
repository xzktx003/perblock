from __future__ import annotations

import pytest

from research_propagation.select_cross_model_conformal_rcca import (
    build_selector,
    split_conformal_quantile,
)


FEATURES = (
    "depth_fraction",
    "lcg_acquisition_score",
    "lcg_mean_gain",
    "lcg_standard_error",
    "v37_acquisition_score",
    "v37_mean",
    "v37_standard_error",
    "aligned_descent_mean",
    "log1p_local_error_mse",
    "log1p_reconstruction_loss_mean",
    "log1p_repair_upper_bound_mean",
)


def _target_probe(blocks: int = 6) -> dict:
    return {
        "dataset": "pile:train",
        "validation_or_test_input": None,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "summary": [
            {
                "block": block,
                "lcg_acquisition_score": 0.1 + 0.01 * block,
                "lcg_mean_gain": 0.2 + 0.01 * block,
                "lcg_standard_error": 0.001,
                "v37_acquisition_score": 0.1 + 0.01 * block,
                "v37_mean": 0.1 + 0.01 * block,
                "v37_standard_error": 0.001,
                "aligned_descent_mean": 0.1 + 0.01 * block,
                "local_error_mse": 0.01,
                "reconstruction_loss_mean": 0.01,
                "repair_upper_bound_mean": 0.01,
            }
            for block in range(blocks)
        ],
    }


def _bank(models: int = 3, blocks: int = 6) -> dict:
    records = []
    for model in range(models):
        for block in range(blocks):
            feature = 0.1 + 0.01 * block
            features = {name: 0.0 for name in FEATURES}
            features["lcg_mean_gain"] = feature
            features["lcg_acquisition_score"] = feature
            # A model-specific offset checks that leave-one-model-out is really
            # exercised rather than fitting and evaluating on the same group.
            label = 0.01 + 0.02 * feature + 0.0001 * model
            records.append(
                {
                    "model_id": f"source_{model}",
                    "block": block,
                    "features": features,
                    "exact_train_nll_gain": label,
                }
            )
    return {
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "label_split": "train",
        "records": records,
    }


def test_split_conformal_quantile_uses_finite_sample_order_statistic() -> None:
    assert split_conformal_quantile([0.1, 0.2, 0.3, 0.4], alpha=0.25) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        split_conformal_quantile([], alpha=0.2)
    with pytest.raises(ValueError):
        split_conformal_quantile([0.1], alpha=1.0)


def test_selector_excludes_target_labels_and_freezes_candidate_free_queue() -> None:
    result = build_selector(
        _target_probe(),
        _bank(),
        target_model_id="target_model",
        calibration_mode="raw",
        alpha=0.2,
        hard_budget=3,
    )
    assert result["status"] in {"calibrated", "calibrated_anchor_fallback"}
    assert result["selection_split"] == "train"
    assert result["calibration_split"] == "train_cross_model_calibration"
    assert len(result["ordered_acquisition_queue"]) <= 3
    assert result["quality_metrics_read"] is False
    assert result["heldout_or_test_read"] is False
    assert result["target_exact_label_used"] is False
    assert result["candidate_checkpoint_written"] is False
    assert result["training_metadata"]["held_out_models"] == ["source_0", "source_1", "source_2"]
    assert result["theorem_contract"]["coverage"].startswith("cross-fitted residual marginal coverage")
    for interval in result["intervals"].values():
        assert interval["proxy_mean"] == interval["calibrated_train_nll_gain"]
        assert interval["proxy_ucb"] == interval["conformal_ucb"]


def test_insufficient_source_models_abstains_to_anchor() -> None:
    result = build_selector(
        _target_probe(),
        _bank(models=1),
        target_model_id="target_model",
        calibration_mode="raw",
        hard_budget=3,
    )
    assert result["status"] == "abstained_insufficient_source_models"
    assert result["ordered_acquisition_queue"] == []
    assert result["screening"]["anchor_fallback_if_queue_empty"] is True


def test_target_exact_labels_are_rejected_even_when_present_in_bank() -> None:
    bank = _bank()
    bank["records"].append(
        {
            "model_id": "target_model",
            "block": 0,
            "features": {name: 0.0 for name in FEATURES},
            "exact_train_nll_gain": 0.3,
        }
    )
    with pytest.raises(ValueError, match="target model"):
        build_selector(
            _target_probe(),
            bank,
            target_model_id="target_model",
            calibration_mode="raw",
        )


def test_base_selector_is_ordering_only_and_must_be_train_only() -> None:
    base = {
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [5, 4, 3],
    }
    result = build_selector(
        _target_probe(),
        _bank(),
        target_model_id="target_model",
        base_selector=base,
        calibration_mode="raw",
        hard_budget=3,
    )
    queue = result["ordered_acquisition_queue"]
    assert queue == [block for block in base["ordered_acquisition_queue"] if block in queue]
    assert result["base_selector_fusion"]["ordering_only"] is True
    bad = dict(base)
    bad["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality"):
        build_selector(
            _target_probe(),
            _bank(),
            target_model_id="target_model",
            base_selector=bad,
            calibration_mode="raw",
        )
