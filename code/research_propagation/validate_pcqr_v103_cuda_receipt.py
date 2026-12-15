#!/usr/bin/env python3
"""Validate a frozen PCQR-V10.3 V4 CUDA transaction receipt."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from research_propagation.validate_pcqr_v102_cuda_receipt import (
    canonical_json_hash,
    sha256_file,
    validate_receipt,
    write_json_exclusive,
)


VALIDATOR_VERSION = "pcqr_v103_cuda_receipt_validator_v1"
RUNTIME_SOURCE_MAPPING = {
    "runner": "runner",
    "base_runner": "base_runner",
    "core": "core",
    "canonicalizer": "canonicalizer",
    "runner_test": "test",
    "base_test": "base_test",
    "canonicalizer_test": "canonicalizer_test",
    "git_head": "git_head",
}


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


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


def _strictly_increasing(values: Any) -> bool:
    return (
        isinstance(values, list)
        and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values)
        and all(lhs < rhs for lhs, rhs in zip(values, values[1:], strict=False))
    )


def _frozen_preflight_contract(
    protocol: dict[str, Any],
    *,
    repo_root: Path,
    checks: dict[str, bool],
    errors: list[str],
) -> tuple[dict[str, Any], Path]:
    meta = _dict(protocol.get("preflight"))
    path = repo_root / str(meta.get("path", ""))
    try:
        preflight = _load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        _record(checks, errors, "frozen_preflight", False, f"cannot load frozen V4 preflight: {exc}")
        return {}, path
    _record(
        checks,
        errors,
        "frozen_preflight",
        sha256_file(path) == meta.get("file_sha256")
        and preflight.get("selfhash") == meta.get("selfhash")
        and canonical_json_hash(preflight) == preflight.get("selfhash")
        and preflight.get("runner") == protocol.get("runner_version")
        and _dict(preflight.get("closure")).get("version") == protocol.get("canonicalizer_version"),
        "frozen V4 preflight file, selfhash, runner, or closure version mismatch",
    )
    tracked = _dict(_dict(preflight.get("hashes")).get("pre"))
    _record(
        checks,
        errors,
        "frozen_preflight",
        len(tracked) == meta.get("tracked_file_count")
        and tracked == _dict(_dict(preflight.get("hashes")).get("post")),
        "frozen V4 preflight tracked universe is incomplete or changed",
    )
    return preflight, path


def _validate_sources(
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    frozen_preflight: dict[str, Any],
    *,
    repo_root: Path,
    verify_current_sources: bool,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    expected = _dict(protocol.get("source_sha256"))
    observed = _dict(receipt.get("source_hashes"))
    expected_runtime = {
        receipt_key: expected.get(protocol_key) for protocol_key, receipt_key in RUNTIME_SOURCE_MAPPING.items()
    }
    _record(
        checks,
        errors,
        "runtime_source_manifest_exact",
        observed == expected_runtime
        and _dict(_dict(frozen_preflight.get("hashes")).get("sources")) == expected_runtime,
        "receipt/frozen-preflight runtime source manifest differs from the V10.3 protocol",
    )
    if verify_current_sources:
        paths = _dict(protocol.get("source_paths"))
        for key, relative in paths.items():
            path = repo_root / str(relative)
            _record(
                checks,
                errors,
                "current_sources_match_frozen",
                path.is_file() and sha256_file(path) == expected.get(key),
                f"current V10.3 source/spec differs from frozen protocol: {relative}",
            )


def _validate_nested_preflight(
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    frozen_preflight: dict[str, Any],
    nested_preflight: dict[str, Any] | None,
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    if not isinstance(nested_preflight, dict):
        _record(checks, errors, "nested_preflight", False, "CUDA output is missing its nested V4 preflight receipt")
        return
    nested_hashes = _dict(nested_preflight.get("hashes"))
    frozen_hashes = _dict(frozen_preflight.get("hashes"))
    _record(
        checks,
        errors,
        "nested_preflight",
        nested_preflight.get("status") == "pass"
        and nested_preflight.get("runner") == protocol.get("runner_version")
        and canonical_json_hash(nested_preflight) == nested_preflight.get("selfhash")
        and nested_preflight.get("protocol") == receipt.get("protocol")
        and nested_hashes.get("sources") == receipt.get("source_hashes")
        and nested_hashes.get("pre") == receipt.get("disk_hashes_pre")
        and nested_hashes.get("post") == receipt.get("disk_hashes_pre")
        and nested_hashes.get("pre") == frozen_hashes.get("pre")
        and nested_preflight.get("construction") == frozen_preflight.get("construction")
        and nested_preflight.get("anchor") == frozen_preflight.get("anchor")
        and nested_preflight.get("fp") == frozen_preflight.get("fp"),
        "nested CUDA preflight is not self-consistent with the receipt and frozen V4 preflight",
    )


def _validate_canonical_payload(
    receipt: dict[str, Any],
    frozen_preflight: dict[str, Any],
    *,
    checks: dict[str, bool],
    errors: list[str],
) -> None:
    payload = receipt.get("exact_transaction_payload")
    if payload is None:
        return
    if not isinstance(payload, dict):
        _record(checks, errors, "canonical_payload", False, "transaction payload is not an object")
        return
    codes = payload.get("selected_code_flat_indices")
    directions = payload.get("selected_code_directions")
    scales = payload.get("selected_scale_group_indices")
    code_values = codes if isinstance(codes, list) else []
    direction_values = directions if isinstance(directions, list) else []
    scale_values = scales if isinstance(scales, list) else []
    anchor = _dict(frozen_preflight.get("anchor"))
    code_shape = anchor.get("pcqr_codes_shape")
    scale_shape = anchor.get("pcqr_scales_shape")
    expected_dtype = _dict(_dict(anchor.get("tensors")).get("scales")).get("dtype")
    code_count = math.prod(code_shape) if isinstance(code_shape, list) else -1
    scale_count = math.prod(scale_shape) if isinstance(scale_shape, list) else -1
    _record(
        checks,
        errors,
        "canonical_payload",
        _strictly_increasing(codes)
        and _strictly_increasing(scales)
        and isinstance(directions, list)
        and len(direction_values) == len(code_values)
        and all(direction in (-1, 1) for direction in direction_values)
        and all(index < code_count for index in code_values)
        and all(index < scale_count for index in scale_values),
        "payload supports are not canonical, unique, direction-aligned, or in range",
    )
    _record(
        checks,
        errors,
        "payload_scale_geometry",
        payload.get("trial_scales_shape") == scale_shape
        and payload.get("trial_scales_dtype") == expected_dtype,
        "payload full-scale tensor geometry differs from the frozen target module",
    )
    tx = _dict(receipt.get("receipt"))
    trust = _dict(tx.get("trust"))
    if trust:
        _record(
            checks,
            errors,
            "trust_geometry",
            trust.get("code_count") == code_count and trust.get("scale_group_count") == scale_count,
            "transaction trust geometry differs from the frozen target module",
        )


def validate_v103_receipt(
    protocol: dict[str, Any],
    receipt: dict[str, Any],
    *,
    repo_root: Path = Path("."),
    verify_current_sources: bool = True,
    nested_preflight: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    frozen_preflight, _ = _frozen_preflight_contract(
        protocol,
        repo_root=repo_root,
        checks=checks,
        errors=errors,
    )
    frozen_tracked = _dict(_dict(frozen_preflight.get("hashes")).get("pre"))
    base = validate_receipt(
        protocol,
        receipt,
        repo_root=repo_root,
        verify_current_sources=False,
        frozen_tracked_hashes={str(key): str(value) for key, value in frozen_tracked.items()},
    )
    _validate_sources(
        protocol,
        receipt,
        frozen_preflight,
        repo_root=repo_root,
        verify_current_sources=verify_current_sources,
        checks=checks,
        errors=errors,
    )
    _validate_nested_preflight(
        protocol,
        receipt,
        frozen_preflight,
        nested_preflight,
        checks=checks,
        errors=errors,
    )
    _validate_canonical_payload(receipt, frozen_preflight, checks=checks, errors=errors)

    base_checks = _dict(base.get("checks"))
    base_checks.update(checks)
    all_errors = list(base.get("errors", [])) + errors
    passed = bool(base.get("receipt_integrity_and_execution_contract_passed")) and not errors
    base.update(
        {
            "validator": VALIDATOR_VERSION,
            "receipt_integrity_and_execution_contract_passed": passed,
            "heldout_evaluation_authorized": passed and receipt.get("status") == "nonzero_commit",
            "heldout_quality_claim_allowed": False,
            "checks": base_checks,
            "errors": all_errors,
        }
    )
    return base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--skip-current-source-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = _load_json(args.protocol)
    receipt = _load_json(args.receipt)
    nested_path = args.receipt.parent / "preflight" / "preflight_result.json"
    nested = _load_json(nested_path) if nested_path.is_file() else None
    result = validate_v103_receipt(
        protocol,
        receipt,
        repo_root=args.repo_root,
        verify_current_sources=not args.skip_current_source_check,
        nested_preflight=nested,
    )
    result.update(
        {
            "protocol_path": str(args.protocol),
            "protocol_file_sha256": sha256_file(args.protocol),
            "receipt_path": str(args.receipt),
            "receipt_file_sha256": sha256_file(args.receipt),
            "nested_preflight_path": str(nested_path),
            "nested_preflight_file_sha256": sha256_file(nested_path) if nested_path.is_file() else None,
        }
    )
    write_json_exclusive(args.output, result)
    passed = bool(result["receipt_integrity_and_execution_contract_passed"])
    print(json.dumps({"passed": passed, "output": str(args.output)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
