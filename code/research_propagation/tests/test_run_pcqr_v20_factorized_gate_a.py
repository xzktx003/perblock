from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from research_propagation.pcqr_v17_fold_certified_projection import FoldGroup, PhysicalEvent
from research_propagation.run_pcqr_v20_factorized_gate_a import (  # type: ignore[import-untyped]
    CORE_VERSION,
    RUNNER_VERSION,
    _benchmark_problem,
    _parse_group_counts,
    _random_factorized_problem,
    _reduced_prefix_groups_from_keep,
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
        exhaustive_cases=200,
        exhaustive_steps=1,
        benchmark_group_counts=(2, 4),
        benchmark_coordinates=4,
        benchmark_steps=1,
        chunk_group_size=2,
    )


def test_source_manifest_is_complete_and_hashes_real_source_files() -> None:
    hashes = source_hashes()

    assert set(hashes) == {"runner", "runner_test", "core", "core_test"}
    assert "core_pyc" not in hashes
    assert all(len(value) == 64 for value in hashes.values())


def test_all_random_and_benchmark_fixtures_pin_all_off_scale_costs_to_zero() -> None:
    for seed in range(20):
        problem = _random_factorized_problem(seed)
        np.testing.assert_array_equal(problem["scale_dev_costs"][:, 0], np.zeros(problem["scale_dev_costs"].shape[0]))
        np.testing.assert_array_equal(problem["scale_audit_costs"][:, 0], np.zeros(problem["scale_audit_costs"].shape[0]))
        assert np.all(problem["scale_dev_costs"][:, 1] >= 0.0)

    for group_count in (2, 8):
        problem = _benchmark_problem(group_count=group_count, coordinate_count=4, seed=1234 + group_count)
        np.testing.assert_array_equal(problem["scale_dev_costs"][:, 0], np.zeros(group_count))
        np.testing.assert_array_equal(problem["scale_audit_costs"][:, 0], np.zeros(group_count))
        assert np.all(problem["scale_dev_costs"][:, 1] >= 0.0)


def test_reduced_prefix_groups_do_not_compact_late_survivor_after_screened_head() -> None:
    groups = (
        FoldGroup(
            group_id="g0",
            scale_dev_cost=0.0,
            scale_audit_cost=0.0,
            off_events=(
                PhysicalEvent("000/e1", 0, -1, -2.0, 0.0),
                PhysicalEvent("001/e2", 1, -1, -1.0, 0.0),
            ),
        ),
    )

    reduced = _reduced_prefix_groups_from_keep(groups, {"000/e1": False, "001/e2": True})

    assert reduced[0].off_events == ()


def test_gate_a_receipt_checks_scope_selfhash_safety_and_saved_json(tmp_path: Path) -> None:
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

    exhaustive = receipt["checks"]["exhaustive_factorized_vs_explicit_safety_suite"]
    assert exhaustive["status"] == "pass"
    assert exhaustive["case_count"] == 200
    assert len(exhaustive["case_hash"]) == 64
    assert exhaustive["strict_improver_case_count"] >= 0
    assert exhaustive["prefix_screened_case_count"] >= 0
    assert exhaustive["v17_strict_route_case_count"] >= 0
    assert exhaustive["v17_removed_option_case_count"] >= 0

    benchmark = receipt["checks"]["factorized_linear_scaling_synthetic_benchmark"]
    assert benchmark["status"] == "pass"
    assert benchmark["group_counts"] == [2, 4]
    assert benchmark["coordinate_count"] == 4
    assert len(benchmark["records"]) == 2
    for record in benchmark["records"]:
        assert record["source_tensor_bytes"] > 0
        assert record["source_reused_bytes"] == record["source_tensor_bytes"]
        assert record["avoided_explicit_action_bytes"] > 0
        assert record["auxiliary_persistent_bytes"] == record["event_identity_payload_bytes"] + record["auxiliary_mask_bytes"]
        assert record["net_new_bytes_saved"] == record["avoided_explicit_action_bytes"] - record["auxiliary_persistent_bytes"]
        assert (
            record["net_tensor_bytes_saved"]
            == record["avoided_explicit_action_bytes"] - record["source_tensor_bytes"] - record["auxiliary_persistent_bytes"]
        )
        assert record["dual_evaluation_count"] == 16
        assert record["max_dual_evaluations"] == 16
        assert record["dense_action_cell_count"] == record["group_count"] * 2 * 4 * 2
        assert record["dual_cell_visits"] == record["dual_evaluation_count"] * record["dense_action_cell_count"]
        assert record["forced_cell_visits"] == record["dense_action_cell_count"]
        assert record["global_full_scan_count"] == record["total_input_pass_count"]
        assert record["total_input_pass_count"] == (
            record["warm_start_span_pass_count"]
            + record["dual_bound_pass_count"]
            + record["forced_pass_count"]
            + record["hash_input_pass_count"]
            + record["prefix_closure_pass_count"]
        )
        assert 0.0 <= record["strict_state_screening_rate"] <= 1.0
        assert 0.0 <= record["strict_action_screening_rate"] <= 1.0
        assert 0.0 <= record["adapter_state_screening_rate"] <= 1.0
        assert 0.0 <= record["adapter_action_screening_rate"] <= 1.0
        assert 0.0 <= record["prefix_event_screening_rate"] <= 1.0
        assert record["validator_rebuild"]["status"] == "pass"


def test_exhaustive_case_hash_is_deterministic_without_benchmark_shape_change(tmp_path: Path) -> None:
    first = run_gate_a(
        output_dir=tmp_path / "first",
        exhaustive_cases=200,
        exhaustive_steps=1,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        benchmark_steps=1,
        chunk_group_size=2,
    )
    second = run_gate_a(
        output_dir=tmp_path / "second",
        exhaustive_cases=200,
        exhaustive_steps=1,
        benchmark_group_counts=(),
        benchmark_coordinates=2,
        benchmark_steps=1,
        chunk_group_size=2,
    )

    first_suite = first["checks"]["exhaustive_factorized_vs_explicit_safety_suite"]
    second_suite = second["checks"]["exhaustive_factorized_vs_explicit_safety_suite"]
    assert first_suite["case_hash"] == second_suite["case_hash"]
    assert first_suite["certified_skip_count"] == second_suite["certified_skip_count"]
    assert first_suite["certified_reduce_count"] == second_suite["certified_reduce_count"]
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
                "3",
                "--benchmark-steps",
                "1",
                "--chunk-group-size",
                "2",
            ]
        )
        == 0
    )
    saved = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
    validate_gate_a_receipt(saved)
    assert saved["checks"]["factorized_linear_scaling_synthetic_benchmark"]["group_counts"] == [2]
    assert _parse_group_counts("") == ()
    with pytest.raises(ValueError, match="positive"):
        _parse_group_counts("2,0")
