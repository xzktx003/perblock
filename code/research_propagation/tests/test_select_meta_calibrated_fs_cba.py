from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_meta_calibrated_fs_cba import build_pre_ranker  # noqa: E402
from research_propagation.compose_fused_meta_train_selector import compose_train_selector  # noqa: E402
from research_propagation.select_fs_cba_policy import _assert_train_selector  # noqa: E402


def _probe(scale: float, *, dataset: str = "wikitext-2-raw-v1:train") -> dict:
    return {
        "method": "raw-signature-probe",
        "source": "synthetic",
        "dataset": dataset,
        "validation_or_test_input": None,
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "summary": [
            {
                "block": block,
                "lcg_acquisition_score": scale * value,
                "lcg_mean_gain": scale * value + 0.1 * block,
                "lcg_standard_error": 0.01 * (block + 1),
                "v37_acquisition_score": 0.5 * scale * value,
                "v37_mean": 0.25 * scale * value,
                "v37_standard_error": 0.001 * (block + 1),
                "aligned_descent_mean": 0.2 * scale * value,
                "repair_upper_bound_mean": 1.0 + block,
                "local_error_mse": 0.2 * block,
                "reconstruction_loss_mean": 0.1 * block,
            }
            for block, value in enumerate([0.1, 1.5, 0.4, 2.2])
        ],
    }


def _bank(tmp_path: Path) -> dict:
    source_a = tmp_path / "qwen8_probe.json"
    source_b = tmp_path / "llama_probe.json"
    source_a.write_text(json.dumps(_probe(1.0)), encoding="utf-8")
    source_b.write_text(json.dumps(_probe(0.8)), encoding="utf-8")
    return {
        "method": "synthetic-cross-model-calibration-bank",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "models": [
            {
                "model_id": "qwen3_8b",
                "raw_signature_probe": source_a.name,
                "labels": {"0": 0.0, "1": 1.0, "2": 0.2, "3": 1.6},
            },
            {
                "model_id": "llama31_8b",
                "raw_signature_probe": source_b.name,
                "labels": {"0": 0.0, "1": 0.7, "2": 0.1, "3": 1.2},
            },
        ],
    }


def _base_selector() -> dict:
    return {
        "method": "synthetic-train-base-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [0, 2, 1, 3],
        "intervals": {
            "0": {"proxy_mean": 10.0, "proxy_ucb": 11.0},
            "1": {"proxy_mean": 1.0, "proxy_ucb": 2.0},
            "2": {"proxy_mean": 9.0, "proxy_ucb": 10.0},
            "3": {"proxy_mean": 0.0, "proxy_ucb": 1.0},
        },
    }


def test_leave_one_model_out_pre_ranker_uses_only_source_models(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    result = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        top_k=2,
        ridge=0.01,
    )

    assert result["cpu_only"] is True
    assert result["selection_mode"] == "standalone_meta"
    assert result["calibration_mode"] == "rank"
    assert result["target_exact_label_used"] is False
    assert result["target_label_audit"] == {
        "policy": "reject_if_target_model_exact_label_present",
        "target_model_id": "qwen3_14b",
        "target_exact_label_rows_seen": 0,
        "target_exact_label_used": False,
        "source_model_ids_used_for_labels": ["llama31_8b", "qwen3_8b"],
    }
    assert result["training_metadata"]["source_model_ids"] == ["llama31_8b", "qwen3_8b"]
    assert result["training_metadata"]["normalization_scope"] == "per_model_feature_rank"
    assert result["ordered_acquisition_queue"] == [3, 1]
    assert result["fusion"]["enabled"] is False
    assert result["fusion"]["meta_weight"] == pytest.approx(0.2)
    assert result["abstention_audit"]["standalone_mode_if_no_base_selector"] is True
    assert len(result["feature_definition"]["feature_names"]) > 4
    json.dumps(result)


def test_fused_prior_keeps_base_selector_strong_candidates(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    base_path = tmp_path / "base_selector.json"
    base = _base_selector()
    base_path.write_text(json.dumps(base), encoding="utf-8")

    result = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        base_selector=base,
        base_selector_path=base_path,
        top_k=2,
        calibration_mode="rank",
        meta_weight=0.2,
    )

    assert result["selection_mode"] == "fused_prior"
    assert result["fusion"]["enabled"] is True
    assert result["fusion"]["meta_weight"] == pytest.approx(0.2)
    assert result["fusion"]["base_weight"] == pytest.approx(0.8)
    assert result["fusion"]["base_selector_sha256"]
    assert result["ordered_acquisition_queue"] == [0, 2]
    assert result["abstention_audit"]["fused_prior_enabled"] is True
    assert result["abstention_audit"]["abstained_from_target_exact_labels"] is True
    top = result["scores"][0]
    assert top["block"] == 0
    assert top["base_proxy_rank"] == pytest.approx(1.0)


def test_base_selector_must_be_train_only(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    base = _base_selector()
    base["selection_split"] = "validation"

    with pytest.raises(ValueError, match="train-only base selector"):
        build_pre_ranker(
            _probe(1.2),
            bank,
            target_model_id="qwen3_14b",
            calibration_bank_path=bank_path,
            base_selector=base,
        )


def test_raw_ridge_baseline_is_still_available(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    result = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        top_k=2,
        calibration_mode="raw",
    )

    assert result["calibration_mode"] == "raw"
    assert result["training_metadata"]["normalization_scope"] == "raw_feature_baseline"
    assert result["scores"][0]["features"]["lcg_acquisition_score"] == pytest.approx(2.64)


def test_robust_z_mode_reports_model_internal_normalization(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    result = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        top_k=2,
        calibration_mode="robust_z",
    )

    assert result["calibration_mode"] == "robust_z"
    assert result["training_metadata"]["normalization_scope"] == "per_model_robust_zscore"
    assert result["target_exact_label_used"] is False
    assert len(result["ordered_acquisition_queue"]) == 2


def test_target_exact_labels_are_rejected(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank["models"].append(
        {
            "model_id": "qwen3_14b",
            "raw_signature_probe": "qwen8_probe.json",
            "labels": {"2": 999.0},
        }
    )
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")

    with pytest.raises(ValueError, match="exact labels for target model"):
        build_pre_ranker(
            _probe(1.2),
            bank,
            target_model_id="qwen3_14b",
            calibration_bank_path=bank_path,
            calibration_mode="rank",
        )


def test_cli_writes_frozen_json(tmp_path: Path) -> None:
    target = tmp_path / "target_probe.json"
    target.write_text(json.dumps(_probe(1.2)), encoding="utf-8")
    bank = tmp_path / "calibration_bank.json"
    bank.write_text(json.dumps(_bank(tmp_path)), encoding="utf-8")
    base = tmp_path / "base_selector.json"
    base.write_text(json.dumps(_base_selector()), encoding="utf-8")
    output = tmp_path / "selector.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(CODE_ROOT / "research_propagation" / "select_meta_calibrated_fs_cba.py"),
            "--target-probe",
            str(target),
            "--calibration-bank",
            str(bank),
            "--target-model-id",
            "qwen3_14b",
            "--top-k",
            "2",
            "--calibration-mode",
            "rank",
            "--base-selector",
            str(base),
            "--meta-weight",
            "0.2",
            "--output",
            str(output),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "ordered_acquisition_queue" in completed.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["selection_mode"] == "fused_prior"
    assert payload["ordered_acquisition_queue"] == [0, 2]
    assert payload["calibration_mode"] == "rank"
    assert payload["fusion"]["base_selector_sha256"]
    assert payload["fusion"]["meta_weight"] == pytest.approx(0.2)
    assert payload["target_label_audit"]["target_exact_label_used"] is False
    assert payload["input_receipt"]["target_probe_sha256"]
    assert payload["input_receipt"]["base_selector_sha256"]


def test_compose_fused_meta_train_selector_preserves_intervals_and_passes_fs_cba_assertion(
    tmp_path: Path,
) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    base = _base_selector()
    base_path = tmp_path / "base_selector.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    meta = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        base_selector=base,
        base_selector_path=base_path,
        top_k=2,
    )
    meta_path = tmp_path / "meta_selector.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    composed = compose_train_selector(
        base,
        meta,
        base_selector_path=base_path,
        meta_selector_path=meta_path,
    )

    _assert_train_selector(composed)
    assert composed["selection_split"] == "train"
    assert composed["ordered_acquisition_queue"] == meta["ordered_acquisition_queue"]
    assert composed["intervals"] == base["intervals"]
    assert composed["soft_max_generate"] == len(meta["ordered_acquisition_queue"])
    assert composed["hard_max_generate"] == len(meta["ordered_acquisition_queue"])
    assert composed["initial_exploitation_blocks"] == meta["ordered_acquisition_queue"]
    assert composed["reserved_exploration_blocks"] == []
    assert composed["composition_audit"]["rederived_budget_views"] is True
    assert composed["composition_audit"]["train_selector_assertion_passed"] is True
    assert composed["fused_meta_provenance"]["meta_selector_sha256"]
    assert composed["fused_meta_provenance"]["fusion"]["meta_weight"] == pytest.approx(0.2)


def test_compose_fused_meta_train_selector_cli_dry_run(tmp_path: Path) -> None:
    bank = _bank(tmp_path)
    bank_path = tmp_path / "calibration_bank.json"
    bank_path.write_text(json.dumps(bank), encoding="utf-8")
    base = _base_selector()
    base_path = tmp_path / "base_selector.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    meta = build_pre_ranker(
        _probe(1.2),
        bank,
        target_model_id="qwen3_14b",
        calibration_bank_path=bank_path,
        base_selector=base,
        base_selector_path=base_path,
        top_k=2,
    )
    meta_path = tmp_path / "meta_selector.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    output = tmp_path / "train_selector_manifest.json"

    completed = subprocess.run(
        [
            sys.executable,
            str(CODE_ROOT / "research_propagation" / "compose_fused_meta_train_selector.py"),
            "--base-selector",
            str(base_path),
            "--meta-selector",
            str(meta_path),
            "--output",
            str(output),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    assert "train_selector_assertion_passed" in completed.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    _assert_train_selector(payload)
    assert payload["ordered_acquisition_queue"] == [0, 2]
    assert payload["initial_exploitation_blocks"] == [0, 2]
    assert payload["reserved_exploration_blocks"] == []
    assert payload["composition_audit"]["compatible_with_run_anchor_calibrated_fs_cba_tcapsynth"] is True
