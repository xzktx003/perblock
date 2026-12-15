from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation import fuse_dcep_sketch_router as fuse  # noqa: E402


def _probe() -> dict:
    return {
        "method": "RAUBA-DCEP-Sketch-packed-coordinate-prior-gate0",
        "source": "source",
        "anchor": "anchor",
        "dataset": "wikitext:wikitext-2-raw-v1:train",
        "bits": 3,
        "group_size": 128,
        "input_audit": {"heldout_or_test_read": False},
        "protocol": {
            "code_sha256": {
                "probe_dcep_sketch_prior.py": "a" * 64,
                "dcep_sketch_prior.py": "b" * 64,
            }
        },
        "scores": [
            {"block": 0, "lower_confidence_bound": 0.1},
            {"block": 1, "lower_confidence_bound": 0.4},
            {"block": 2, "lower_confidence_bound": 0.3},
            {"block": 3, "lower_confidence_bound": 0.2},
        ],
        "residual_norm": [9.0, 1.0, 10.0, 8.0],
        "module_sample_audit": [
            {
                "module": "model.layers.0.mlp.down_proj",
                "bpw": {
                    "logical_params": 10,
                    "storage_bits": {"qweight": 30, "qzeros": 2, "scales": 8},
                },
            },
            {
                "module": "model.layers.1.mlp.down_proj",
                "bpw": {
                    "logical_params": 30,
                    "storage_bits": {"qweight": 90, "qzeros": 6, "scales": 24},
                },
            },
        ],
    }


def test_rank_fusion_uses_registered_lcb_and_response_formula(tmp_path: Path) -> None:
    input_path = tmp_path / "probe.json"
    input_path.write_text(json.dumps(_probe()), encoding="utf-8")

    result = fuse.build_fusion_result(
        probe=_probe(),
        probe_path=input_path,
        selected_count=2,
        historical_positive_blocks=[0, 2],
    )

    # LCB ranks: block1=1, block2=2, block3=3, block0=4.
    # Response ranks: block2=1, block0=2, block3=3, block1=4.
    # Fused ranks: block2=3, block1=5, block0=6, block3=6.
    assert result["selected_blocks"] == [2, 1]
    by_block = {row["block"]: row for row in result["rankings"]}
    assert by_block[2]["rank_lcb"] == 2
    assert by_block[2]["rank_response"] == 1
    assert by_block[2]["fused_rank"] == 3
    assert result["posthoc_recall"]["recall"] == 0.5
    assert result["audit"]["historical_positive_blocks_used_for_ranking"] is False
    assert result["audit"]["candidate_checkpoints_written"] == 0
    assert result["source_code_sha256"]["probe_dcep_sketch_prior.py"] == "a" * 64


def test_effective_bpw_is_logical_parameter_weighted() -> None:
    bpw = fuse.effective_bpw_from_probe(_probe())

    assert bpw["available"] is True
    assert bpw["metric"] == "qlinear_packed_storage_bpw_including_scales_zeros"
    assert bpw["not_whole_model_effective_average_bits"] is True
    assert bpw["logical_params"] == 40
    assert bpw["storage_bits"] == 160
    assert bpw["qlinear_packed_storage_bpw_including_scales_zeros"] == pytest.approx(4.0)
    assert bpw["anchor_effective_average_bits_reference"]["value"] == pytest.approx(5.101838)
    assert bpw["anchor_effective_average_bits_reference"]["used_for_selection"] is False


def test_cli_writes_frozen_selection_and_loads_posthoc_only(tmp_path: Path) -> None:
    input_path = tmp_path / "probe.json"
    output_path = tmp_path / "fused.json"
    report_path = tmp_path / "report.md"
    positives = tmp_path / "positives.json"
    input_path.write_text(json.dumps(_probe()), encoding="utf-8")
    positives.write_text(json.dumps({"blocks": [1, 2]}), encoding="utf-8")

    fuse.main(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--k",
            "3",
            "--historical-positive-file",
            str(positives),
            "--report",
            str(report_path),
        ]
    )

    result = json.loads(output_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    assert result["selected_blocks"] == [2, 1, 0]
    assert result["posthoc_recall"]["hits"] == [1, 2]
    assert result["input_probe_sha256"] == fuse._sha256_file(input_path)
    assert "## 实验目的" in report
    assert "## 实验原理" in report
    assert "## 实验步骤" in report
    assert "## 实验配置" in report
    assert "## 实验结果" in report
    assert "## Gate-0 判定" in report
    assert "不是整模型 effective average bits" in report


def test_rejects_heldout_probe_and_does_not_fallback_to_history(tmp_path: Path) -> None:
    probe = _probe()
    probe["input_audit"]["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="heldout/test"):
        fuse.build_fusion_result(probe=probe, probe_path=tmp_path / "probe.json")

    # Even when positives favor block 3, frozen formula still selects block 2 first.
    input_path = tmp_path / "probe.json"
    input_path.write_text(json.dumps(_probe()), encoding="utf-8")
    result = fuse.build_fusion_result(
        probe=_probe(),
        probe_path=input_path,
        selected_count=1,
        historical_positive_blocks=[3],
    )
    assert result["selected_blocks"] == [2]
    assert result["posthoc_recall"]["recall"] == 0.0
