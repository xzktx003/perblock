from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import pytest

from research_propagation.run_pcqr_v17_statistics_gate_b import (  # type: ignore[import-untyped]
    FULL_FORWARD_BACKWARD_PASSES,
    MODULE_UNIVERSE,
    StatisticsGateBConfig,
    protocol_manifest,
    run_cpu_preflight,
    source_manifest,
    source_manifest_hash,
)
from research_propagation.validate_pcqr_v17_statistics_gate_b import (  # type: ignore[import-untyped]
    main,
    result_selfhash,
    sha256_file,
    sha256_json,
    validate_files,
)


REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _resign(result: dict) -> dict:
    updated = copy.deepcopy(result)
    updated["selfhash"] = result_selfhash(updated)
    return updated


def _expand_to_full_module_universe(records: list[dict]) -> list[dict]:
    expanded: list[dict] = []
    for index, module_name in enumerate(MODULE_UNIVERSE):
        record = copy.deepcopy(records[index % len(records)])
        record["module_name"] = module_name
        expanded.append(record)
    return expanded


def _valid_case(tmp_path: Path) -> tuple[dict, dict, Path, Path]:
    preflight = dataclasses.asdict(run_cpu_preflight(StatisticsGateBConfig(enforce_code_output_root=False)))
    records = _expand_to_full_module_universe(preflight["module_records"])
    model_hash = sha256_json({"kind": "test_model_disk_identity", "model": preflight["protocol_manifest"]["model"]})
    construction_hash = sha256_json(
        {
            "kind": "test_construction_disk_identity",
            "construction_manifest": preflight["protocol_manifest"]["construction_manifest"],
        }
    )
    protocol = {
        "validator_protocol_version": "pcqr_v17_statistics_gate_b_validation_protocol_v1",
        "runner_protocol_manifest_hash": preflight["protocol_manifest"]["protocol_manifest_hash"],
        "source_manifest": source_manifest(),
        "source_manifest_hash": source_manifest_hash(),
        "model_disk_identity_hash": model_hash,
        "construction_disk_identity_hash": construction_hash,
    }
    protocol_path = tmp_path / "protocol.json"
    _write_json(protocol_path, protocol)

    result = {
        "runner_version": preflight["runner_version"],
        "mode": "cuda_statistics_gate_b",
        "status": "pass",
        "protocol_manifest": protocol_manifest(StatisticsGateBConfig(enforce_code_output_root=False)),
        "protocol_file_sha256": sha256_file(protocol_path),
        "source_manifest": source_manifest(),
        "source_manifest_hash": source_manifest_hash(),
        "model_manifest_hash": model_hash,
        "model_disk_identity": {
            "model_disk_identity_hash": model_hash,
            "anchor_model_dir": preflight["protocol_manifest"]["anchor_model_dir"],
            "fp_model_dir": preflight["protocol_manifest"]["fp_model_dir"],
        },
        "construction_manifest_hash": construction_hash,
        "construction_disk_identity": {
            "construction_disk_identity_hash": construction_hash,
            "construction_manifest": preflight["protocol_manifest"]["construction_manifest"],
        },
        "module_order": list(MODULE_UNIVERSE),
        "module_records": records,
        "module_records_hash": sha256_json(records),
        "counts": {
            "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
            "baseline_forward": FULL_FORWARD_BACKWARD_PASSES,
            "backward": FULL_FORWARD_BACKWARD_PASSES,
            "full_model_replays": 0,
            "hard_materializations": 0,
            "candidate_checkpoints": 0,
            "temporary_checkpoints": 0,
        },
        "cost_counters": {
            "wall_seconds": 1.0,
            "cpu_rss_bytes": 1,
            "cuda_allocated_peak_bytes": 1,
            "cuda_reserved_peak_bytes": 1,
            "full_forward_backward_passes": FULL_FORWARD_BACKWARD_PASSES,
            "full_model_replays": 0,
            "candidate_checkpoint_bytes": 0,
            "temporary_checkpoint_bytes": 0,
            "hard_materialized_patch_bytes": 0,
            "accumulator_bytes": preflight["cost_counters"]["accumulator_bytes"],
        },
        "artifact_bytes": {
            "candidate_checkpoint": 0,
            "temporary_checkpoint": 0,
            "hard_materialized_patch": 0,
        },
        "wall_seconds": 1.0,
        "peak_cuda_allocated_bytes": 1,
        "peak_cuda_reserved_bytes": 1,
    }
    result["selfhash"] = result_selfhash(result)
    result_path = tmp_path / "result.json"
    _write_json(result_path, result)
    return result, protocol, result_path, protocol_path


def _validate_dicts(tmp_path: Path, result: dict, protocol: dict, protocol_path: Path | None = None) -> dict:
    result_path = tmp_path / "tampered_result.json"
    effective_protocol_path = protocol_path or (tmp_path / "tampered_protocol.json")
    _write_json(result_path, result)
    if protocol_path is None:
        _write_json(effective_protocol_path, protocol)
    return validate_files(result_path=result_path, protocol_path=effective_protocol_path, repo_root=REPO_ROOT)


def test_validator_accepts_runner_shaped_gate_b_receipt_and_cli_writes_json(tmp_path: Path) -> None:
    _result, _protocol, result_path, protocol_path = _valid_case(tmp_path)

    validation = validate_files(result_path=result_path, protocol_path=protocol_path, repo_root=REPO_ROOT)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is True
    assert validation["errors"] == []
    assert "cannot independently reconstruct real CUDA statistics" in validation["claim_boundary"]

    output = tmp_path / "validation.json"
    assert main(
        [
            "--result",
            str(result_path),
            "--protocol",
            str(protocol_path),
            "--output",
            str(output),
            "--repo-root",
            str(REPO_ROOT),
        ]
    ) == 0
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["status"] == "pass"


def test_validator_rejects_ordinary_unresigned_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["module_records"][0]["dev_binding"]["statistics_hash"] = "0" * 64

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["result_selfhash"] is False


def test_validator_rejects_resigned_source_manifest_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["source_manifest"]["v17_core"] = "0" * 64
    result["source_manifest_hash"] = sha256_json(result["source_manifest"])
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["source_manifest_hash"] is False


def test_validator_rejects_resigned_protocol_manifest_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["protocol_manifest"]["model"] = "Qwen3-4B-Instruct-2507-tampered"
    payload = {k: v for k, v in result["protocol_manifest"].items() if k != "protocol_manifest_hash"}
    result["protocol_manifest"]["protocol_manifest_hash"] = sha256_json(payload)
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["runner_protocol_manifest_valid"] is False
    assert validation["checks"]["runner_protocol_manifest_hash"] is False


def test_validator_rejects_resigned_protocol_file_binding_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, _protocol_path = _valid_case(tmp_path)
    protocol["runner_protocol_manifest_hash"] = "0" * 64
    protocol_path = tmp_path / "new_protocol.json"
    _write_json(protocol_path, protocol)
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["formal_protocol_file_hash"] is False
    assert validation["checks"]["runner_protocol_manifest_hash"] is False


def test_validator_rejects_resigned_identity_and_cross_field_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["model_manifest_hash"] = "1" * 64
    result["model_disk_identity"]["model_disk_identity_hash"] = "2" * 64
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["model_disk_identity_hash"] is False


def test_validator_rejects_resigned_cost_and_decision_semantic_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["counts"]["full_forward_backward_passes"] = 4
    result["module_records"][0]["v17_ran_dp"] = True
    result["module_records_hash"] = sha256_json(result["module_records"])
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["three_forward_backward_passes"] is False
    assert validation["checks"]["v18_skip_incumbent_semantics"] is False


def test_validator_rejects_resigned_mgda_reject_with_route_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    reject = next(record for record in result["module_records"] if record["status"] == "mgda_rejected")
    reject["method_comparison"]["v11_dev_route_hash"] = "a" * 64
    result["module_records_hash"] = sha256_json(result["module_records"])
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["mgda_reject_no_route"] is False


def test_validator_rejects_resigned_module_records_hash_tamper(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["module_records"][1]["timing_seconds"]["v17_exact_dp_adapter_and_validation"] = -1.0
    result = _resign(result)

    validation = _validate_dicts(tmp_path, result, protocol, protocol_path)
    assert validation["receipt_integrity_and_gate_b_contract_passed"] is False
    assert validation["checks"]["module_records_hash"] is False
    assert validation["checks"]["module_timing_nonnegative"] is False


def test_validator_cli_returns_nonzero_on_failure(tmp_path: Path) -> None:
    result, protocol, _result_path, protocol_path = _valid_case(tmp_path)
    result["artifact_bytes"]["candidate_checkpoint"] = 128
    result = _resign(result)
    result_path = tmp_path / "bad_result.json"
    _write_json(result_path, result)
    output = tmp_path / "bad_validation.json"

    assert (
        main(
            [
                "--result",
                str(result_path),
                "--protocol",
                str(protocol_path),
                "--output",
                str(output),
                "--repo-root",
                str(REPO_ROOT),
            ]
        )
        == 1
    )
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["checks"]["zero_replay_materialization_checkpoint"] is False


def test_protocol_file_hash_is_actual_file_sha256(tmp_path: Path) -> None:
    result, _protocol, _result_path, protocol_path = _valid_case(tmp_path)
    assert result["protocol_file_sha256"] == sha256_file(protocol_path)
