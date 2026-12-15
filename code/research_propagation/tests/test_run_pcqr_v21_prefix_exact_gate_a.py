from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from research_propagation.run_pcqr_v21_prefix_exact_gate_a import (  # type: ignore[import-untyped]
    CORE_VERSION,
    RUNNER_VERSION,
    _parse_group_counts,
    add_receipt_selfhash,
    main,
    run_gate_a,
    source_hashes,
    validate_gate_a_receipt,
    validate_receipt_selfhash,
)


def _small_receipt(tmp_path: Path) -> dict[str, Any]:
    return run_gate_a(
        output_dir=tmp_path,
        exhaustive_cases=240,
        benchmark_group_counts=(2, 4),
        benchmark_coordinates=4,
        chunk_group_size=2,
    )


def test_source_manifest_includes_runner_core_tests_and_v17_v18_v20_sources() -> None:
    hashes = source_hashes()

    assert set(hashes) == {"runner", "runner_test", "core", "core_test", "v17_core", "v18_core", "v20_core"}
    assert "core_pyc" not in hashes
    assert all(len(value) == 64 for value in hashes.values())


def test_gate_a_receipt_checks_scope_hashes_controls_and_accounting(tmp_path: Path) -> None:
    receipt = _small_receipt(tmp_path)
    saved = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))

    assert saved == receipt
    validate_receipt_selfhash(receipt)
    validate_gate_a_receipt(receipt)
    assert receipt["status"] == "pass"
    assert receipt["runner_version"] == RUNNER_VERSION
    assert receipt["core_version"] == CORE_VERSION
    assert receipt["config"]["device"] == "cpu"
    assert "not Qwen accuracy" in receipt["claim_scope"]

    exhaustive = receipt["checks"]["exhaustive_prefix_exact_safety_suite"]
    assert exhaustive["status"] == "pass"
    assert exhaustive["case_count"] == 240
    assert len(exhaustive["case_hash"]) == 64
    assert exhaustive["anti_compaction_audit_repair"]["status"] == "pass"
    assert exhaustive["total_v17_option_comparison_count"] > 0
    assert exhaustive["strict_improver_case_count"] >= 0

    benchmark = receipt["checks"]["fair_synthetic_controls_benchmark"]
    assert benchmark["status"] == "pass"
    assert benchmark["group_counts"] == [2, 4]
    assert benchmark["coordinate_count"] == 4
    assert len(benchmark["records"]) == 2
    for record in benchmark["records"]:
        v21 = record["v21"]
        assert v21["candidate_object_count"] == 0
        assert v21["transient_python_event_row_count"] == 0
        assert v21["source_reused_bytes"] > 0
        assert v21["numeric_bytes"] > 0
        assert v21["source_read_pass_count"] == 4
        assert v21["factorize_sort_pass_count"] == 2
        assert v21["validator_rebuild"]["status"] == "pass"
        assert {control["name"] for control in record["controls"]} == {
            "v18_style_post_menu_suffix_control",
            "numeric_profile_cache_control",
        }
        for control in record["controls"]:
            assert isinstance(control["route_matches_v21"], bool)
            assert len(control["route_identity_hash"]) == 64
            assert control["source_read_pass_count"] == 1
            assert control["sort_pass_count"] == 1
            assert control["wall_seconds"] >= 0.0


def test_receipt_tamper_source_pyc_and_minimum_case_semantics(tmp_path: Path) -> None:
    receipt = _small_receipt(tmp_path)

    tampered = dict(receipt)
    tampered["status"] = "fail"
    with pytest.raises(ValueError, match="selfhash mismatch"):
        validate_receipt_selfhash(tampered)

    forged_source = dict(receipt)
    forged_source["source_sha256"] = dict(receipt["source_sha256"])
    forged_source["source_sha256"]["runner"] = "0" * 64
    resigned = add_receipt_selfhash(forged_source)
    validate_receipt_selfhash(resigned)
    with pytest.raises(ValueError, match="source_sha256"):
        validate_gate_a_receipt(resigned)

    pyc_source = dict(receipt)
    pyc_source["source_sha256"] = dict(receipt["source_sha256"])
    pyc_source["source_sha256"]["runner_pyc"] = "1" * 64
    pyc_resigned = add_receipt_selfhash(pyc_source)
    with pytest.raises(ValueError, match="pyc"):
        validate_gate_a_receipt(pyc_resigned)

    with pytest.raises(ValueError, match="at least 240"):
        run_gate_a(output_dir=None, exhaustive_cases=239, benchmark_group_counts=())


def test_case_hash_is_deterministic_without_benchmark_shape_change(tmp_path: Path) -> None:
    first = run_gate_a(
        output_dir=tmp_path / "first",
        exhaustive_cases=240,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        chunk_group_size=2,
    )
    second = run_gate_a(
        output_dir=tmp_path / "second",
        exhaustive_cases=240,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        chunk_group_size=2,
    )

    first_suite = first["checks"]["exhaustive_prefix_exact_safety_suite"]
    second_suite = second["checks"]["exhaustive_prefix_exact_safety_suite"]
    assert first_suite["case_hash"] == second_suite["case_hash"]
    assert first_suite["certified_skip_count"] == second_suite["certified_skip_count"]
    assert first_suite["certified_reduce_count"] == second_suite["certified_reduce_count"]


def test_cli_writes_result_and_parse_rejects_bad_group_count(tmp_path: Path) -> None:
    output_dir = tmp_path / "cli"
    assert (
        main(
            [
                "--output-dir",
                str(output_dir),
                "--exhaustive-cases",
                "240",
                "--benchmark-groups",
                "2",
                "--benchmark-coordinates",
                "3",
                "--chunk-group-size",
                "2",
            ]
        )
        == 0
    )
    saved = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    validate_gate_a_receipt(saved)
    assert saved["checks"]["fair_synthetic_controls_benchmark"]["group_counts"] == [2]
    assert _parse_group_counts("") == ()
    with pytest.raises(ValueError, match="positive"):
        _parse_group_counts("2,0")
