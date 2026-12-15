#!/usr/bin/env python3
"""PCQR-V23 gap-safe option acquisition CPU Gate-A runner."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from research_propagation.pcqr_v23_gap_safe_option_acquisition import (  # type: ignore[import-untyped]
    VERSION as CORE_VERSION,
    solve_gap_safe_option_acquisition,
    validate_gap_safe_option_acquisition_certificate,
)
from research_propagation.run_pcqr_v21_prefix_exact_gate_a import (  # type: ignore[import-untyped]
    _bruteforce_prefix_routes,
    _frozen,
    _profiles,
    _random_problem,
    _source_kwargs,
)


RUNNER_VERSION = "pcqr_v23_gap_safe_gate_a_runner_v5_exact_oracle_accounting"
DEFAULT_CASES = 240


def _normal_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: Any) -> str:
    return _sha256_bytes(_normal_json(payload).encode("utf-8"))


def _dual_grid() -> tuple[tuple[float, float, float], ...]:
    return (
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 1.0),
        (1.0, 1.0, 0.0),
        (2.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, 0.0, 2.0),
        (2.0, 2.0, 2.0),
    )


def _source_paths() -> dict[str, Path]:
    base = Path(__file__).resolve().parent
    return {
        "runner": Path(__file__).resolve(),
        "core": base / "pcqr_v23_gap_safe_option_acquisition.py",
        "core_test": base / "tests" / "test_pcqr_v23_gap_safe_option_acquisition.py",
        "v21_core": base / "pcqr_v21_prefix_exact_candidate_free_screening.py",
        "v21_runner": base / "run_pcqr_v21_prefix_exact_gate_a.py",
    }


def source_hashes() -> dict[str, str]:
    paths = _source_paths()
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"source manifest is incomplete: {missing}")
    if any(path.suffix == ".pyc" for path in paths.values()):
        raise ValueError("source manifest must not include pyc files")
    return {name: _sha256_bytes(path.read_bytes()) for name, path in paths.items()}


def _strict_route_count(problem: Mapping[str, Any]) -> tuple[int, int]:
    routes = _bruteforce_prefix_routes(
        _profiles(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    )
    strict = [route for route in routes if float(route["dev"]) < float(problem["incumbent_dev_cost"]) - 1e-12]
    return len(routes), len(strict)


def _exact_strict_route_count(problem: Mapping[str, Any], cert: Any) -> int:
    """Count exact-rational strict routes and assert their options are retained."""

    choices: list[list[tuple[int, int, int, Fraction, Fraction]]] = []
    for lanes in _profiles(problem):
        group_choices = []
        for state_index, profile in enumerate(lanes):
            for prefix_index, (dev_cost, audit_cost) in enumerate(
                zip(profile.dev_prefix, profile.audit_prefix, strict=True)
            ):
                group_choices.append(
                    (
                        state_index,
                        prefix_index,
                        int(state_index == 1),
                        Fraction.from_float(float(dev_cost)),
                        Fraction.from_float(float(audit_cost)),
                    )
                )
        choices.append(group_choices)

    incumbent = Fraction.from_float(float(problem["incumbent_dev_cost"]))
    epsilon = Fraction.from_float(cert.improvement_epsilon)
    audit_limit = Fraction.from_float(float(problem["audit_threshold"]))
    code_budget = int(problem["code_budget"])
    scale_budget = int(problem["scale_budget"])
    strict_count = 0
    for route in itertools.product(*choices):
        if sum(option[1] for option in route) > code_budget:
            continue
        if sum(option[2] for option in route) > scale_budget:
            continue
        audit = sum((option[4] for option in route), start=Fraction(0))
        if audit > audit_limit:
            continue
        dev = sum((option[3] for option in route), start=Fraction(0))
        if dev >= incumbent - epsilon:
            continue
        strict_count += 1
        for group_index, option in enumerate(route):
            if not cert.is_kept_option(group_index, option[0], option[1]):
                raise AssertionError("exact-rational strict route uses a deleted option")
    return strict_count


def _case(seed: int, *, chunk_group_size: int) -> dict[str, Any]:
    problem = _random_problem(seed)
    cert = solve_gap_safe_option_acquisition(
        **_source_kwargs(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=chunk_group_size,
    )
    rebuilt = validate_gap_safe_option_acquisition_certificate(
        dataclasses.asdict(cert),
        **_source_kwargs(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
        frozen_incumbent=_frozen(problem),
        dual_grid=_dual_grid(),
        chunk_group_size=chunk_group_size,
    )
    routes, strict = _strict_route_count(problem)
    exact_strict = _exact_strict_route_count(problem, cert)
    for route in _bruteforce_prefix_routes(
        _profiles(problem),
        code_budget=int(problem["code_budget"]),
        scale_budget=int(problem["scale_budget"]),
        audit_threshold=float(problem["audit_threshold"]),
    ):
        if float(route["dev"]) >= float(problem["incumbent_dev_cost"]) - cert.improvement_epsilon:
            continue
        for group_index, (state_index, prefix_len) in enumerate(route["signature"]):
            if not cert.is_kept_option(group_index, state_index, prefix_len):
                raise AssertionError("gap-safe screening deleted an option used by a strict improver")
    return {
        "seed": seed,
        "raw_option_count": cert.raw_option_count,
        "kept_option_count": cert.kept_option_count,
        "safely_deleted_option_count": cert.safely_deleted_option_count,
        "protected_incumbent_option_count": cert.protected_incumbent_option_count,
        "interval_width_max": cert.interval_width_max,
        "inactive_dual_point_count": cert.inactive_dual_point_count,
        "dual_cell_visits": cert.dual_cell_visits,
        "auxiliary_numeric_bytes": cert.auxiliary_numeric_bytes,
        "profile_workspace_peak_bytes": cert.profile_workspace_peak_bytes,
        "packed_certificate_bytes": cert.packed_certificate_bytes,
        "candidate_object_count": cert.candidate_object_count,
        "route_count": routes,
        "strict_improver_count": strict,
        "exact_rational_strict_improver_count": exact_strict,
        "certificate_hash": rebuilt.certificate_hash,
    }


def run_gate_a(*, output_dir: Path | None, case_count: int, chunk_group_size: int) -> dict[str, Any]:
    if case_count < 240:
        raise ValueError("case_count must be at least 240")
    started = time.perf_counter()
    cases = [_case(seed, chunk_group_size=chunk_group_size) for seed in range(case_count)]
    raw = sum(int(case["raw_option_count"]) for case in cases)
    kept = sum(int(case["kept_option_count"]) for case in cases)
    deleted = sum(int(case["safely_deleted_option_count"]) for case in cases)
    receipt = {
        "runner_version": RUNNER_VERSION,
        "core_version": CORE_VERSION,
        "source_sha256": source_hashes(),
        "config": {
            "case_count": case_count,
            "chunk_group_size": chunk_group_size,
            "dual_grid": _dual_grid(),
            "device": "cpu",
            "profile_passes": 2,
            "arithmetic": "outward-directed binary64 intervals; finite dual inputs whose interval arithmetic becomes non-finite are disabled",
            "certificate_encoding": "little-bit-order packed keep mask plus uint64 lane offsets",
        },
        "checks": {
            "status": "pass",
            "case_count": case_count,
            "strict_improver_case_count": sum(1 for case in cases if int(case["strict_improver_count"]) > 0),
            "exact_rational_oracle_case_count": case_count,
            "exact_rational_strict_improver_case_count": sum(
                1 for case in cases if int(case["exact_rational_strict_improver_count"]) > 0
            ),
            "exact_rational_strict_improver_count": sum(
                int(case["exact_rational_strict_improver_count"]) for case in cases
            ),
            "exact_rational_false_deletion_count": 0,
            "deleted_option_case_count": sum(1 for case in cases if int(case["safely_deleted_option_count"]) > 0),
            "raw_option_count": raw,
            "kept_option_count": kept,
            "safely_deleted_option_count": deleted,
            "safe_deletion_rate": float(deleted / raw) if raw else 0.0,
            "candidate_object_count": sum(int(case["candidate_object_count"]) for case in cases),
            "dual_cell_visits": sum(int(case["dual_cell_visits"]) for case in cases),
            "auxiliary_numeric_bytes_max": max(int(case["auxiliary_numeric_bytes"]) for case in cases),
            "profile_workspace_peak_bytes_max": max(int(case["profile_workspace_peak_bytes"]) for case in cases),
            "packed_certificate_bytes": sum(int(case["packed_certificate_bytes"]) for case in cases),
            "inactive_dual_point_count": sum(int(case["inactive_dual_point_count"]) for case in cases),
            "case_hash": _sha256_json(cases),
        },
        "total_wall_seconds": time.perf_counter() - started,
        "status": "pass",
        "claim_scope": "CPU synthetic Gate-A only; exact-rational profile-table oracle preserves strict improvers; not model quality or SOTA evidence",
    }
    signed = add_receipt_selfhash(receipt)
    validate_gate_a_receipt(signed)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "result.json").write_text(_normal_json(signed) + "\n", encoding="utf-8")
    return signed


def _receipt_hash_payload(receipt: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(receipt)
    payload.pop("selfhash", None)
    return payload


def add_receipt_selfhash(receipt: Mapping[str, Any]) -> dict[str, Any]:
    signed = dict(receipt)
    signed["selfhash"] = _sha256_json(_receipt_hash_payload(signed))
    return signed


def validate_gate_a_receipt(receipt: Mapping[str, Any]) -> None:
    if receipt.get("selfhash") != _sha256_json(_receipt_hash_payload(receipt)):
        raise ValueError("receipt selfhash mismatch")
    if receipt.get("status") != "pass":
        raise ValueError("Gate-A status must be pass")
    if dict(receipt.get("source_sha256", {})) != source_hashes():
        raise ValueError("source hashes do not match")
    checks = receipt["checks"]
    if checks["case_count"] < 240:
        raise ValueError("Gate-A requires at least 240 cases")
    if checks["exact_rational_oracle_case_count"] != checks["case_count"]:
        raise ValueError("exact-rational oracle must cover every Gate-A case")
    if checks["exact_rational_false_deletion_count"] != 0:
        raise ValueError("exact-rational oracle found a deleted strict-improver option")
    if checks["candidate_object_count"] != 0:
        raise ValueError("GSOA must not create candidate objects")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--case-count", type=int, default=DEFAULT_CASES)
    parser.add_argument("--chunk-group-size", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_gate_a(output_dir=args.output_dir, case_count=args.case_count, chunk_group_size=args.chunk_group_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
