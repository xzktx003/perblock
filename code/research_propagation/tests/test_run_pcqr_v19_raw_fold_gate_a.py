from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from research_propagation.run_pcqr_v19_raw_fold_gate_a import (  # type: ignore[import-untyped]
    CORE_VERSION,
    RUNNER_VERSION,
    _parse_group_counts,
    main,
    run_gate_a,
    source_hashes,
    validate_receipt_selfhash,
)


def _small_receipt(tmp_path: Path) -> dict[str, Any]:
    return run_gate_a(
        output_dir=tmp_path,
        exhaustive_cases=200,
        exhaustive_steps=2,
        benchmark_group_counts=(2, 4),
        benchmark_coordinates=3,
        benchmark_directions=2,
        benchmark_steps=1,
    )


def test_source_manifest_is_complete_and_hashes_real_files() -> None:
    hashes = source_hashes()

    assert "runner" in hashes
    assert "runner_test" in hashes
    assert "core_test" in hashes
    assert "core" in hashes
    assert "core_pyc" not in hashes
    assert all(len(value) == 64 for value in hashes.values())


def test_gate_a_receipt_checks_safety_scope_selfhash_and_saved_json(tmp_path: Path) -> None:
    receipt = _small_receipt(tmp_path)
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    assert saved == receipt
    validate_receipt_selfhash(receipt)
    assert receipt["status"] == "pass"
    assert receipt["runner_version"] == RUNNER_VERSION
    assert receipt["core_version"] == CORE_VERSION
    assert receipt["config"]["device"] == "cpu"
    assert "not Qwen accuracy" in receipt["claim_scope"]
    exhaustive = receipt["checks"]["exhaustive_safety_suite"]
    assert exhaustive["status"] == "pass"
    assert exhaustive["case_count"] == 200
    assert len(exhaustive["case_hash"]) == 64
    benchmark = receipt["checks"]["linear_scaling_synthetic_benchmark"]
    assert benchmark["status"] == "pass"
    assert benchmark["group_counts"] == [2, 4]
    assert len(benchmark["records"]) == 2
    for record in benchmark["records"]:
        assert record["input_tensor_bytes"] > 0
        assert record["dual_evaluation_count"] == 16
        assert record["forced_state_count"] == record["group_count"] * 2
        assert record["dense_action_cell_count"] == record["group_count"] * 2 * 3 * 2
        assert record["dual_cell_visits"] == record["dual_evaluation_count"] * record["dense_action_cell_count"]
        assert record["forced_cell_visits"] == record["dense_action_cell_count"]
        assert record["global_full_scan_count"] == record["dual_evaluation_count"] + 1
        assert record["certificate_hash_input_bytes_streamed"] == record["input_tensor_bytes"]
        assert 0.0 <= record["strict_state_screening_rate"] <= 1.0
        assert 0.0 <= record["strict_action_screening_rate"] <= 1.0
        assert record["certificate_mask_payload_bytes"] > 0
        assert record["validator_rebuild"]["status"] == "pass"


def test_exhaustive_case_hash_is_deterministic_without_benchmark_shape_change(tmp_path: Path) -> None:
    first = run_gate_a(
        output_dir=tmp_path / "first",
        exhaustive_cases=200,
        exhaustive_steps=1,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        benchmark_directions=2,
        benchmark_steps=1,
    )
    second = run_gate_a(
        output_dir=tmp_path / "second",
        exhaustive_cases=200,
        exhaustive_steps=1,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        benchmark_directions=2,
        benchmark_steps=1,
    )

    first_suite = first["checks"]["exhaustive_safety_suite"]
    second_suite = second["checks"]["exhaustive_safety_suite"]
    assert first_suite["case_hash"] == second_suite["case_hash"]
    assert first_suite["certified_skip_count"] == second_suite["certified_skip_count"]
    assert first_suite["strict_improver_case_count"] == second_suite["strict_improver_case_count"]


def test_receipt_tamper_and_failure_semantics(tmp_path: Path) -> None:
    receipt = _small_receipt(tmp_path)

    tampered = dict(receipt)
    tampered["status"] = "fail"
    with pytest.raises(ValueError, match="selfhash mismatch"):
        validate_receipt_selfhash(tampered)

    missing = dict(receipt)
    missing.pop("selfhash")
    with pytest.raises(ValueError, match="selfhash mismatch"):
        validate_receipt_selfhash(missing)

    with pytest.raises(ValueError, match="at least 200"):
        run_gate_a(output_dir=None, exhaustive_cases=199, benchmark_group_counts=())


def test_cli_writes_result_and_parse_rejects_bad_group_count(tmp_path: Path) -> None:
    output_dir = tmp_path / "cli"
    assert (
        main(
            [
                "--output-dir",
                str(output_dir),
                "--exhaustive-cases",
                "200",
                "--exhaustive-steps",
                "1",
                "--benchmark-groups",
                "2",
                "--benchmark-coordinates",
                "2",
                "--benchmark-directions",
                "2",
                "--benchmark-steps",
                "1",
            ]
        )
        == 0
    )
    saved = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    validate_receipt_selfhash(saved)
    assert saved["checks"]["linear_scaling_synthetic_benchmark"]["group_counts"] == [2]
    assert _parse_group_counts("") == ()
    with pytest.raises(ValueError, match="positive"):
        _parse_group_counts("2,0")
