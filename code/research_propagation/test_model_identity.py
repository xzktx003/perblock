from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from model_identity import (
    build_identity_report,
    expected_billions_from_tag,
    expected_parameter_interval,
)


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("qwen3_4b", 4.0),
        ("qwen3_14b_autoround", 14.0),
        ("llama31_8b", 8.0),
        ("model_1p7b_trial", 1.7),
        ("model_without_scale", None),
    ],
)
def test_expected_billions_from_tag(tag: str, expected: float | None) -> None:
    assert expected_billions_from_tag(tag) == expected


def test_expected_parameter_interval_rejects_four_billion_alias_for_small_model() -> None:
    lower, upper = expected_parameter_interval(4.0)
    assert lower == pytest.approx(3.0)
    assert upper == pytest.approx(5.0)
    assert not lower <= 0.6 <= upper


def _write_checkpoint(root: Path) -> None:
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "test_model",
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 2,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "embed.weight": torch.zeros(8, 4, dtype=torch.bfloat16),
            "layer.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        },
        root / "model.safetensors",
    )


def test_build_identity_report_reads_tensor_headers(tmp_path: Path) -> None:
    model = tmp_path / "model"
    _write_checkpoint(model)
    report = build_identity_report(model, "toy")

    assert report["checkpoint"]["stored_parameter_count"] == 48
    assert report["checkpoint"]["tensor_count"] == 2
    assert report["checkpoint"]["dtypes"] == ["BF16"]
    assert report["architecture"]["hidden_size"] == 4
    assert report["scale_validation"]["status"] == "unverified"
    assert report["scale_validation"]["passed"] is True


def test_required_size_tag_fails_when_absent(tmp_path: Path) -> None:
    model = tmp_path / "model"
    _write_checkpoint(model)
    report = build_identity_report(model, "toy", require_size_tag=True)

    assert report["scale_validation"]["passed"] is False
    assert "does not encode" in report["scale_validation"]["reasons"][0]


def test_mismatched_size_tag_fails(tmp_path: Path) -> None:
    model = tmp_path / "model"
    _write_checkpoint(model)
    report = build_identity_report(model, "toy_4b", require_size_tag=True)

    assert report["scale_validation"]["status"] == "failed"
    assert report["scale_validation"]["passed"] is False
