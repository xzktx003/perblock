#!/usr/bin/env python3
"""Validate AIR-PCQR V17 statistics Gate-B result receipts.

The validator is intentionally evidence-scoped.  It validates integrity,
protocol/source bindings, disk-identity bindings, cost-policy invariants, and
per-module cross-field semantics in a completed receipt.  It does not claim to
recompute the real CUDA statistics or rerun the route objectives from a receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research_propagation.run_pcqr_v17_statistics_gate_b import (  # type: ignore[import-untyped]
    AUDIT_EPSILON,
    FULL_FORWARD_BACKWARD_PASSES,
    MODULE_UNIVERSE,
    RUNNER_VERSION,
    StatisticsGateBConfig,
    protocol_manifest,
    source_manifest,
    source_manifest_hash,
    validate_protocol_manifest,
)


VALIDATOR_VERSION = "pcqr_v17_statistics_gate_b_validator_v1"
CLAIM_BOUNDARY = (
    "Validator checks receipt integrity, protocol/source/disk-identity bindings, "
    "zero-artifact execution policy, and module-level decision semantics. It "
    "cannot independently reconstruct real CUDA statistics or route objectives "
    "from a receipt alone."
)
_HASH_KEYS = {
    "hash",
    "selfhash",
    "source_manifest_hash",
    "model_manifest_hash",
    "construction_manifest_hash",
    "module_records_hash",
    "protocol_file_sha256",
    "runner_protocol_manifest_hash",
    "model_disk_identity_hash",
    "construction_disk_identity_hash",
}


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def sha256_json(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_selfhash(result: Mapping[str, Any]) -> str:
    return sha256_json({key: value for key, value in result.items() if key != "selfhash"})


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _json_normalized(value: Any) -> Any:
    return json.loads(canonical_json_bytes(value).decode("utf-8"))


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _is_nonnegative_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(float(value)) and value >= 0


def _close(left: Any, right: Any, *, tol: float = 2e-6) -> bool:
    if not isinstance(left, int | float) or isinstance(left, bool):
        return False
    if not isinstance(right, int | float) or isinstance(right, bool):
        return False
    scale = max(abs(float(left)), abs(float(right)), 1.0)
    return math.isclose(float(left), float(right), rel_tol=tol, abs_tol=tol * scale)


def _record(checks: dict[str, bool], errors: list[str], name: str, condition: bool, message: str) -> None:
    passed = bool(condition)
    checks[name] = checks.get(name, True) and passed
    if not passed:
        errors.append(message)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _flatten_expected_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    expected = _dict(protocol.get("expected"))
    flattened = dict(protocol)
    flattened.update(expected)
    return flattened


def _check_protocol_file_hash(
    *,
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
    protocol_path: Path,
    checks: dict[str, bool],
    errors: list[str],
) -> str:
    actual = sha256_file(protocol_path)
    declared_candidates = [
        result.get("protocol_file_sha256"),
        protocol.get("protocol_file_sha256"),
        protocol.get("file_sha256"),
    ]
    declared = next((item for item in declared_candidates if item is not None), None)
    _record(
        checks,
        errors,
        "formal_protocol_file_hash",
        _is_hash(actual) and declared == actual,
        "formal protocol file hash is missing or does not match the provided protocol file",
    )
    return actual


def _check_result_integrity(
    result: Mapping[str, Any],
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    observed = result.get("selfhash")
    _record(
        checks,
        errors,
        "result_selfhash",
        _is_hash(observed) and observed == result_selfhash(result),
        "result selfhash mismatch",
    )
    _record(
        checks,
        errors,
        "status_mode",
        result.get("runner_version") == RUNNER_VERSION
        and result.get("status") == "pass"
        and result.get("mode") == "cuda_statistics_gate_b",
        "result status/mode/runner_version does not match completed CUDA statistics Gate-B",
    )


def _check_protocol_and_sources(
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
    *,
    repo_root: Path,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    observed_manifest = _dict(result.get("protocol_manifest"))
    try:
        validate_protocol_manifest(observed_manifest)
    except Exception as exc:  # noqa: BLE001 - validator reports all mismatches together.
        _record(checks, errors, "runner_protocol_manifest_valid", False, f"runner protocol_manifest invalid: {exc}")
    else:
        _record(checks, errors, "runner_protocol_manifest_valid", True, "")

    expected_manifest = protocol_manifest(StatisticsGateBConfig(enforce_code_output_root=False))
    expected = _flatten_expected_protocol(protocol)
    _record(
        checks,
        errors,
        "runner_protocol_manifest_hash",
        _json_normalized(observed_manifest) == _json_normalized(expected_manifest)
        and observed_manifest.get("protocol_manifest_hash") == expected_manifest.get("protocol_manifest_hash")
        and expected.get("runner_protocol_manifest_hash") == observed_manifest.get("protocol_manifest_hash"),
        "runner protocol_manifest is not the frozen V17 Gate-B manifest or is not bound in protocol",
    )

    current_sources = source_manifest()
    current_source_hash = source_manifest_hash()
    observed_sources = _dict(result.get("source_manifest"))
    _record(
        checks,
        errors,
        "source_manifest_hash",
        observed_sources == current_sources
        and result.get("source_manifest_hash") == current_source_hash
        and expected.get("source_manifest_hash") == current_source_hash
        and _dict(expected.get("source_manifest")) == current_sources,
        "receipt/protocol source manifest does not match current V17 Gate-B source files",
    )

    # Also verify every current file path exists under the requested repo root.
    current_source_paths = {
        "runner": "code/research_propagation/run_pcqr_v17_statistics_gate_b.py",
        "test": "code/research_propagation/tests/test_run_pcqr_v17_statistics_gate_b.py",
        "v11_statistics": "code/research_propagation/pcqr_v11_streaming_statistics.py",
        "v16_adapter": "code/research_propagation/pcqr_v16_v11_adapter.py",
        "v17_adapter": "code/research_propagation/pcqr_v17_v11_fold_adapter.py",
        "v17_core": "code/research_propagation/pcqr_v17_fold_certified_projection.py",
        "v18_precertificate": "code/research_propagation/pcqr_v18_fold_dominance_precertificate.py",
        "v11_runner_reference": "code/research_propagation/run_pcqr_v11_block28_pilot.py",
        "v102_loader_reference": "code/research_propagation/run_pcqr_v102_single_module.py",
    }
    source_path_ok = True
    for key, relative in current_source_paths.items():
        path = repo_root / relative
        source_path_ok = source_path_ok and path.is_file() and sha256_file(path) == current_sources.get(key)
    _record(
        checks,
        errors,
        "current_source_hashes",
        source_path_ok,
        "one or more current source files differ from the receipt/source manifest",
    )


def _check_disk_identities(
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    expected = _flatten_expected_protocol(protocol)
    model_identity = _dict(result.get("model_disk_identity"))
    construction_identity = _dict(result.get("construction_disk_identity"))
    model_hash = result.get("model_manifest_hash")
    construction_hash = result.get("construction_manifest_hash")
    nested_model_hash = model_identity.get("model_disk_identity_hash")
    nested_construction_hash = construction_identity.get("construction_disk_identity_hash")
    _record(
        checks,
        errors,
        "model_disk_identity_hash",
        _is_hash(model_hash)
        and model_hash == nested_model_hash
        and model_hash == expected.get("model_disk_identity_hash"),
        "model disk identity hash is missing or not bound across result/protocol/nested identity",
    )
    _record(
        checks,
        errors,
        "construction_disk_identity_hash",
        _is_hash(construction_hash)
        and construction_hash == nested_construction_hash
        and construction_hash == expected.get("construction_disk_identity_hash"),
        "construction disk identity hash is missing or not bound across result/protocol/nested identity",
    )


def _check_execution_costs(
    result: Mapping[str, Any],
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    counts = _dict(result.get("counts"))
    counters = _dict(result.get("cost_counters"))
    artifacts = _dict(result.get("artifact_bytes"))
    protocol = _dict(result.get("protocol_manifest"))
    policy = _dict(protocol.get("artifact_policy"))
    _record(
        checks,
        errors,
        "three_forward_backward_passes",
        counts.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES
        and counters.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES
        and protocol.get("full_forward_backward_passes") == FULL_FORWARD_BACKWARD_PASSES,
        "Gate-B did not record exactly three construction forward/backward passes",
    )
    _record(
        checks,
        errors,
        "zero_replay_materialization_checkpoint",
        counts.get("full_model_replays") == 0
        and counts.get("hard_materializations") == 0
        and counts.get("candidate_checkpoints") == 0
        and counts.get("temporary_checkpoints") == 0
        and counters.get("full_model_replays") == 0
        and counters.get("candidate_checkpoint_bytes") == 0
        and counters.get("temporary_checkpoint_bytes") == 0
        and counters.get("hard_materialized_patch_bytes") == 0
        and artifacts.get("candidate_checkpoint") == 0
        and artifacts.get("temporary_checkpoint") == 0
        and artifacts.get("hard_materialized_patch") == 0
        and policy.get("replay_after_patch") is False
        and policy.get("hard_materialize_or_apply_qparams") is False
        and policy.get("write_checkpoint") is False,
        "receipt violates zero replay/materialization/candidate/temp checkpoint policy",
    )
    _record(
        checks,
        errors,
        "nonnegative_global_timing_and_memory",
        all(
            _is_nonnegative_number(value)
            for value in (
                result.get("wall_seconds"),
                result.get("peak_cuda_allocated_bytes"),
                result.get("peak_cuda_reserved_bytes"),
                counters.get("wall_seconds"),
                counters.get("cpu_rss_bytes"),
                counters.get("cuda_allocated_peak_bytes"),
                counters.get("cuda_reserved_peak_bytes"),
                counters.get("accumulator_bytes"),
            )
        ),
        "global timing/memory fields must be finite and non-negative",
    )


def _check_row_hashes(binding: Mapping[str, Any], fold_ids: Sequence[Any]) -> bool:
    rows = _list(binding.get("row_tensor_hashes"))
    if [row[0] for row in rows if isinstance(row, list | tuple) and row] != list(fold_ids):
        return False
    for item in rows:
        if not isinstance(item, list | tuple) or len(item) != 2:
            return False
        hashes = _dict(item[1])
        if not hashes:
            return False
        for key, value in hashes.items():
            if str(key).endswith("_hash") and not _is_hash(value):
                return False
    return True


def _check_statistics_binding(binding: Mapping[str, Any], *, split: str, expected_fold_ids: Sequence[str]) -> bool:
    summary = _dict(binding.get("statistics_summary"))
    fold_ids = _list(binding.get("fold_ids"))
    if binding.get("split") != split or fold_ids != list(expected_fold_ids):
        return False
    if not set(fold_ids).issubset(set(expected_fold_ids)):
        return False
    required_hashes = [binding.get("statistics_hash"), binding.get("metric_hash"), binding.get("mgda_hash")]
    if not all(_is_hash(value) for value in required_hashes):
        return False
    if not isinstance(binding.get("mgda_accepted"), bool) or not isinstance(binding.get("mgda_common_descent"), bool):
        return False
    if not isinstance(binding.get("mgda_reason"), str):
        return False
    expected_count = len(expected_fold_ids)
    if summary.get("reconstruction_folds") != expected_count or summary.get("terminal_folds") != expected_count:
        return False
    if len(_list(summary.get("reconstruction_fold_tokens"))) != expected_count:
        return False
    if len(_list(summary.get("terminal_fold_tokens"))) != expected_count:
        return False
    if summary.get("dense_activation_bytes_retained") != 0:
        return False
    for key, value in summary.items():
        if str(key).endswith("_hash") and not _is_hash(value):
            return False
    return _check_row_hashes(binding, expected_fold_ids)


def _check_module_record(
    record: Mapping[str, Any],
    *,
    expected_dev_fold_ids: Sequence[str],
    expected_audit_fold_ids: Sequence[str],
    checks: dict[str, bool],
    errors: list[str],
) -> dict[str, Any]:
    module_name = str(record.get("module_name"))
    prefix = f"module:{module_name}"
    dev = _dict(record.get("dev_binding"))
    audit = _dict(record.get("audit_binding"))
    comparison = _dict(record.get("method_comparison"))
    status = record.get("status")
    decision = record.get("v18_decision")

    fold_ok = (
        _list(dev.get("fold_ids")) == list(expected_dev_fold_ids)
        and _list(audit.get("fold_ids")) == list(expected_audit_fold_ids)
        and set(_list(dev.get("fold_ids"))).isdisjoint(set(_list(audit.get("fold_ids"))))
    )
    _record(checks, errors, "module_fold_identity", fold_ok, f"{prefix} dev/audit fold ids are invalid or overlapping")
    _record(
        checks,
        errors,
        "module_statistics_hashes",
        _check_statistics_binding(dev, split="development", expected_fold_ids=expected_dev_fold_ids)
        and _check_statistics_binding(audit, split="audit", expected_fold_ids=expected_audit_fold_ids)
        and dev.get("statistics_hash") != audit.get("statistics_hash"),
        f"{prefix} statistics/metric/MGDA/row hashes are invalid",
    )

    timing = _dict(record.get("timing_seconds"))
    _record(
        checks,
        errors,
        "module_timing_nonnegative",
        all(_is_nonnegative_number(value) for value in timing.values()),
        f"{prefix} timing_seconds contains a negative or non-finite value",
    )

    if status == "mgda_rejected":
        no_route = (
            decision is None
            and record.get("v18_certificate_hash") is None
            and record.get("v17_ran_dp") is False
            and _list(record.get("v17_frontier_counts")) == []
            and record.get("profile_count") == 0
            and isinstance(record.get("reject_reason"), str)
            and comparison.get("v11_dev_route_hash") is None
            and comparison.get("v16_dev_joint_hash") is None
            and comparison.get("v17_certificate_hash") is None
            and comparison.get("v17_status") is None
        )
        _record(checks, errors, "mgda_reject_no_route", no_route, f"{prefix} MGDA reject still carries route/DP fields")
    elif status == "ok":
        common_ok = (
            dev.get("mgda_accepted") is True
            and dev.get("mgda_common_descent") is True
            and audit.get("mgda_accepted") is True
            and audit.get("mgda_common_descent") is True
            and _is_hash(comparison.get("v11_dev_route_hash"))
            and _is_hash(comparison.get("v16_dev_joint_hash"))
            and isinstance(comparison.get("v11_dev_routable"), bool)
        )
        _record(checks, errors, "ok_modules_have_route_hashes", common_ok, f"{prefix} ok module lacks accepted MGDA or route hashes")
        if decision == "certified_skip":
            skip_ok = (
                record.get("v17_ran_dp") is False
                and comparison.get("v17_certificate_hash") is None
                and comparison.get("v17_status") == "certified_skip_incumbent"
                and _close(comparison.get("support_jaccard_v11_v17"), 1.0)
                and _close(comparison.get("scale_support_jaccard_v11_v17"), 1.0)
                and _close(comparison.get("v17_selected_dev_cost"), comparison.get("v17_incumbent_dev_cost"))
                and _close(comparison.get("v17_audit_gap_to_incumbent"), 0.0)
                and _close(comparison.get("objective_gap_v17_minus_v11"), 0.0)
            )
            _record(
                checks,
                errors,
                "v18_skip_incumbent_semantics",
                skip_ok,
                f"{prefix} V18 certified_skip does not have incumbent/no-DP semantics",
            )
        elif decision == "survivor":
            frontier_counts = _list(record.get("v17_frontier_counts"))
            profile_count = record.get("profile_count")
            audit_gap = comparison.get("v17_audit_gap_to_incumbent")
            selected_dev = comparison.get("v17_selected_dev_cost")
            incumbent_dev = comparison.get("v17_incumbent_dev_cost")
            survivor_ok = (
                record.get("v17_ran_dp") is True
                and _is_hash(record.get("v18_certificate_hash"))
                and _is_hash(comparison.get("v17_certificate_hash"))
                and isinstance(comparison.get("v17_status"), str)
                and bool(frontier_counts)
                and all(isinstance(value, int) and value >= 0 for value in frontier_counts)
                and isinstance(profile_count, int)
                and profile_count > 0
                and isinstance(audit_gap, int | float)
                and float(audit_gap) <= AUDIT_EPSILON + 2e-6
                and isinstance(selected_dev, int | float)
                and isinstance(incumbent_dev, int | float)
                and float(selected_dev) <= float(incumbent_dev) + 2e-6
            )
            _record(checks, errors, "survivor_dp_fields", survivor_ok, f"{prefix} survivor/DP fields are invalid")
        else:
            _record(checks, errors, "module_decision_known", False, f"{prefix} has unknown V18 decision")
    else:
        _record(checks, errors, "module_status_known", False, f"{prefix} has unknown status")

    return {
        "module_name": module_name,
        "status": status,
        "v18_decision": decision,
        "v17_ran_dp": record.get("v17_ran_dp"),
    }


def _check_modules(
    result: Mapping[str, Any],
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> list[dict[str, Any]]:
    records = _list(result.get("module_records"))
    protocol = _dict(result.get("protocol_manifest"))
    split = _dict(protocol.get("construction_split"))
    expected_dev_fold_ids = [str(item) for item in _list(split.get("development_fold_ids"))]
    expected_audit_fold_ids = [str(item) for item in _list(split.get("audit_fold_ids"))]
    _record(
        checks,
        errors,
        "module_order",
        _list(result.get("module_order", list(MODULE_UNIVERSE))) == list(MODULE_UNIVERSE)
        and [record.get("module_name") for record in records] == list(MODULE_UNIVERSE),
        "module order does not match frozen V17 Gate-B module universe",
    )
    observed_hash = result.get("module_records_hash")
    _record(
        checks,
        errors,
        "module_records_hash",
        _is_hash(observed_hash) and observed_hash == sha256_json(records),
        "module_records_hash mismatch",
    )
    summaries: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record, Mapping):
            summaries.append(
                _check_module_record(
                    record,
                    expected_dev_fold_ids=expected_dev_fold_ids,
                    expected_audit_fold_ids=expected_audit_fold_ids,
                    checks=checks,
                    errors=errors,
                )
            )
        else:
            _record(checks, errors, "module_record_object", False, "module_records entry is not an object")
    return summaries


def validate_gate_b_result(
    *,
    result: Mapping[str, Any],
    protocol: Mapping[str, Any],
    protocol_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    protocol_hash = _check_protocol_file_hash(
        result=result,
        protocol=protocol,
        protocol_path=protocol_path,
        checks=checks,
        errors=errors,
    )
    _check_result_integrity(result, checks=checks, errors=errors)
    _check_protocol_and_sources(result, protocol, repo_root=repo_root, checks=checks, errors=errors)
    _check_disk_identities(result, protocol, checks=checks, errors=errors)
    _check_execution_costs(result, checks=checks, errors=errors)
    module_summaries = _check_modules(result, checks=checks, errors=errors)
    passed = all(checks.values()) and not errors
    return {
        "validator_version": VALIDATOR_VERSION,
        "status": "pass" if passed else "fail",
        "receipt_integrity_and_gate_b_contract_passed": passed,
        "checks": checks,
        "errors": errors,
        "result_selfhash": result.get("selfhash"),
        "formal_protocol_file_sha256": protocol_hash,
        "module_count": len(_list(result.get("module_records"))),
        "module_summaries": module_summaries,
        "claim_boundary": CLAIM_BOUNDARY,
    }


def validate_files(*, result_path: Path, protocol_path: Path, repo_root: Path) -> dict[str, Any]:
    return validate_gate_b_result(
        result=_load_json(result_path),
        protocol=_load_json(protocol_path),
        protocol_path=protocol_path,
        repo_root=repo_root,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate V17 statistics Gate-B result receipt.")
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    args = parser.parse_args(argv)

    validation = validate_files(
        result_path=args.result,
        protocol_path=args.protocol,
        repo_root=args.repo_root.resolve(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(validation, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": validation["status"], "output": str(args.output)}, sort_keys=True))
    return 0 if validation["receipt_integrity_and_gate_b_contract_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
