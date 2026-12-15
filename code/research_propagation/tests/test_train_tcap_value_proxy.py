from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.train_tcap_value_proxy import fit_calibrator  # noqa: E402


def _clean_probe() -> dict:
    rows = [
        {"block": i, "score": 0.1 * i, "standard_error": 0.01 + 0.001 * i}
        for i in range(8)
    ]
    return {
        "scores": rows,
        "block_linear_displacement_gain": [0.1 + i for i in range(8)],
        "residual_norm": [0.2 + 0.1 * i for i in range(8)],
        "cotangent_norm": [1.0 / (i + 1) for i in range(8)],
        "input_audit": {"selection_split": "train", "heldout_or_test_read": False},
    }


def test_fit_calibrator_is_train_only_and_records_conformal_bound(tmp_path: Path) -> None:
    exact = {
        "source": "development-model",
        "validation_or_test_input": None,
        "summary": [{"block": i, "mean_nll_gain": 0.001 * i} for i in range(8)],
    }
    exact_path = tmp_path / "exact.json"
    exact_path.write_text(json.dumps(exact), encoding="utf-8")
    result = fit_calibrator(_clean_probe(), [exact_path], conformal_alpha=0.1)
    assert result["status"] == "calibrated"
    assert result["utility_unit"] == "train_nll_gain"
    assert result["development_sample_count"] == 8
    assert result["conformal_radius"] >= 0.0
    assert result["audit"]["quality_metrics_read"] is False


def test_fit_calibrator_rejects_quality_field(tmp_path: Path) -> None:
    exact = {
        "quality_metrics": {"wiki_ppl": 9.0},
        "summary": [{"block": i, "mean_nll_gain": 0.001 * i} for i in range(8)],
    }
    exact_path = tmp_path / "exact_bad.json"
    exact_path.write_text(json.dumps(exact), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden"):
        fit_calibrator(_clean_probe(), [exact_path])
