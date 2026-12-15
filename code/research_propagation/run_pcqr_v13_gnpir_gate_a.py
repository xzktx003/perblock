#!/usr/bin/env python3
"""Pure CPU PCQR-V13 GNPIR Gate-A synthetic runner.

This runner does not load a model, launch CUDA, compute real JVPs, materialize
weights, or write checkpoints.  It builds deterministic synthetic inputs for
the V13 algebraic router, validates every certificate, and writes one
timestamped ``result.json`` directory under ``code/``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    PairGateManifest,
    build_fold_logit_response,
    build_gauss_newton_pair_selection,
    build_pair_gate_manifest,
    ce_logit_hessian_bilinear,
    fold_response_manifest_hash,
    route_identity_universe_hash,
    validate_gauss_newton_pair_selection,
)


MODULE_ORDER = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_IDENTITY_HASH = hashlib.sha256(b"pcqr-v13-gnpir-synthetic-construction").hexdigest()
FOLD_IDENTITY_HASHES = tuple(hashlib.sha256(f"pcqr-v13-gnpir-fold-{fold}".encode()).hexdigest() for fold in range(3))
SOURCE_MANIFEST_HASH = hashlib.sha256(b"pcqr-v13-gnpir-synthetic-first-order-gate").hexdigest()
PROBABILITY_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/output/pcqr_v13_gnpir_gate_a")
CLAIM_BOUNDARY = "CPU algebra only: frozen-logit linearization Gauss-Newton Gate A; no model calls, no JVP calls, no GPU, no materialization, no checkpoint, no held-out guarantee"


BASE_RESPONSES: dict[str, tuple[tuple[float, ...], ...]] = {
    "m0": ((1.0, 0.0, -1.0), (0.5, 0.0, -0.5)),
    "m1": ((0.0, 1.0, -1.0), (0.0, 0.5, -0.5)),
    "m2": ((-1.0, 1.0, 0.0), (-0.5, 0.5, 0.0)),
    "m3": ((1.0, 1.0, -2.0), (0.5, 0.5, -1.0)),
    "m4": ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
    "m5": ((0.5, -1.0, 0.5), (0.25, -0.5, 0.25)),
    "m6": ((-0.5, -0.5, 1.0), (-0.25, -0.25, 0.5)),
}


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_code_root() -> Path:
    return Path("code").resolve()


def _ensure_code_output_root(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    code_root = _repo_code_root()
    if resolved != code_root and code_root not in resolved.parents:
        raise ValueError(f"--output-dir must resolve under {code_root}")
    return resolved


def _timestamp_dir(output_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    target = output_root / stamp
    target.mkdir(parents=True, exist_ok=False)
    return target


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(
            module_name=name,
            route_certificate_hash=_sha(f"pcqr-v13-route-{name}"),
            projected_step_hash=_sha(f"pcqr-v13-projected-step-{name}"),
        )
        for name in MODULE_ORDER
    )


def _all_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((lhs, rhs) for left, lhs in enumerate(MODULE_ORDER) for rhs in MODULE_ORDER[left + 1 :])


def _manifest(eligible_pairs: tuple[tuple[str, str], ...] | None = None) -> PairGateManifest:
    return build_pair_gate_manifest(
        module_order=MODULE_ORDER,
        eligible_pairs=_all_pairs() if eligible_pairs is None else eligible_pairs,
        source_manifest_hash=SOURCE_MANIFEST_HASH,
    )


def _fold_responses(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    responses: Mapping[str, tuple[tuple[float, ...], ...]],
    first_order: Mapping[str, tuple[float, float]],
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows: list[FoldLogitResponse] = []
        reconstruction_delta, terminal_delta = first_order[route.module_name]
        for fold_index in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold_index,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_IDENTITY_HASH,
                    fold_identity_hash=FOLD_IDENTITY_HASHES[fold_index],
                    probability_rows=PROBABILITY_ROWS,
                    response_rows=responses[route.module_name],
                    reconstruction_first_order_delta=reconstruction_delta,
                    terminal_first_order_delta=terminal_delta,
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _build_and_validate_case(
    *,
    name: str,
    routes: tuple[ModuleRouteIdentity, ...],
    responses: Mapping[str, tuple[tuple[float, ...], ...]],
    first_order: Mapping[str, tuple[float, float]],
    expected_status: str,
    expected_pair: tuple[str, str] | None,
    checks: dict[str, Any],
    manifest: PairGateManifest | None = None,
) -> dict[str, Any]:
    gate_manifest = _manifest() if manifest is None else manifest
    fold_responses = _fold_responses(routes, responses=responses, first_order=first_order)
    route_hash = route_identity_universe_hash(routes)
    response_hash = fold_response_manifest_hash(fold_responses)
    certificate = build_gauss_newton_pair_selection(
        module_order=MODULE_ORDER,
        routes=routes,
        fold_responses=fold_responses,
        pair_gate_manifest=gate_manifest,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_IDENTITY_HASH,
        expected_fold_identity_hashes=FOLD_IDENTITY_HASHES,
        expected_pair_gate_manifest_hash=gate_manifest.manifest_hash,
    )
    validate_gauss_newton_pair_selection(
        certificate,
        module_order=MODULE_ORDER,
        routes=routes,
        fold_responses=fold_responses,
        pair_gate_manifest=gate_manifest,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_IDENTITY_HASH,
        expected_fold_identity_hashes=FOLD_IDENTITY_HASHES,
        expected_pair_gate_manifest_hash=gate_manifest.manifest_hash,
    )
    selected_pair = None if certificate.selected_pair is None else certificate.selected_pair.pair_modules
    if certificate.status != expected_status:
        raise RuntimeError(f"{name}: expected status {expected_status}, got {certificate.status}")
    if selected_pair != expected_pair:
        raise RuntimeError(f"{name}: expected selected pair {expected_pair}, got {selected_pair}")
    return {
        "name": name,
        "checks": checks,
        "expected_status": expected_status,
        "expected_selected_pair": expected_pair,
        "route_identity_universe_hash": route_hash,
        "fold_response_manifest_hash": response_hash,
        "first_order_pair_gate_manifest_hash": gate_manifest.manifest_hash,
        "route_identities": tuple(dataclasses.asdict(route) for route in routes),
        "pair_gate_manifest": dataclasses.asdict(gate_manifest),
        "certificate": dataclasses.asdict(certificate),
    }


def _case_baseline(routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, Any]:
    first_order = {name: (-0.2, -1.5) for name in MODULE_ORDER}
    result = _build_and_validate_case(
        name="baseline_decomposition_21_pairs",
        routes=routes,
        responses=BASE_RESPONSES,
        first_order=first_order,
        expected_status="selected",
        expected_pair=("m0", "m4"),
        checks={"assert_21_pairs": True, "assert_self_cross_combined_decomposition": True},
    )
    certificate = result["certificate"]
    if len(certificate["pair_universe"]) != 21:
        raise RuntimeError("baseline did not enumerate exactly 21 pairs")
    pair = next(item for item in certificate["pair_universe"] if tuple(item["pair_modules"]) == ("m0", "m1"))
    if any(score["decomposition_abs_error"] > score["decomposition_tolerance"] for score in pair["fold_scores"]):
        raise RuntimeError("baseline decomposition check failed")
    return result


def _case_zero_cross(routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, Any]:
    zeros = {name: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for name in MODULE_ORDER}
    first_order = {name: (1000.0, -0.1 * (7 - index)) for index, name in enumerate(MODULE_ORDER)}
    return _build_and_validate_case(
        name="zero_cross_additive_degeneracy",
        routes=routes,
        responses=zeros,
        first_order=first_order,
        expected_status="selected",
        expected_pair=("m0", "m1"),
        checks={"assert_zero_cross": True, "assert_reconstruction_audit_only": True},
    )


def _case_positive_cross(routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, Any]:
    responses = {
        "m0": ((1.0, 0.0, -1.0), (1.0, 0.0, -1.0)),
        "m1": ((10.0, 0.0, -10.0), (10.0, 0.0, -10.0)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 1.0, -1.0)),
        "m3": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m4": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m5": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        "m6": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    }
    first_order = {
        "m0": (0.0, -1.0),
        "m1": (0.0, -0.99),
        "m2": (0.0, -0.98),
        "m3": (0.0, 0.5),
        "m4": (0.0, 0.5),
        "m5": (0.0, 0.5),
        "m6": (0.0, 0.5),
    }
    result = _build_and_validate_case(
        name="positive_cross_changes_additive_top2",
        routes=routes,
        responses=responses,
        first_order=first_order,
        expected_status="selected",
        expected_pair=("m0", "m2"),
        checks={"additive_top2": ("m0", "m1"), "assert_positive_cross_penalizes_additive_top2": True},
    )
    original_top2 = next(item for item in result["certificate"]["pair_universe"] if tuple(item["pair_modules"]) == ("m0", "m1"))
    if original_top2["fold_scores"][0]["cross_bilinear"] <= 0:
        raise RuntimeError("positive-cross case did not create positive cross for original additive Top2")
    return result


def _case_negative_cross(routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, Any]:
    responses = {
        "m0": ((1.0, 0.0, -1.0), (1.0, 0.0, -1.0)),
        "m1": ((-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 1.0, -1.0)),
        "m3": ((0.5, -0.5, 0.0), (0.5, -0.5, 0.0)),
        "m4": ((0.25, 0.25, -0.5), (0.25, 0.25, -0.5)),
        "m5": ((0.2, -0.4, 0.2), (0.2, -0.4, 0.2)),
        "m6": ((-0.2, -0.2, 0.4), (-0.2, -0.2, 0.4)),
    }
    first_order = {name: (0.0, -0.1) for name in MODULE_ORDER}
    result = _build_and_validate_case(
        name="negative_cross_complementarity",
        routes=routes,
        responses=responses,
        first_order=first_order,
        expected_status="selected",
        expected_pair=("m0", "m1"),
        checks={"assert_negative_cross_selected": True},
    )
    selected = result["certificate"]["selected_pair"]
    if selected["fold_scores"][0]["cross_bilinear"] >= 0:
        raise RuntimeError("negative-cross case did not select a complementary pair")
    return result


def _case_all_positive_fail_closed(routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, Any]:
    zeros = {name: ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)) for name in MODULE_ORDER}
    first_order = {name: (0.0, 0.01) for name in MODULE_ORDER}
    result = _build_and_validate_case(
        name="all_positive_gn_fail_closed",
        routes=routes,
        responses=zeros,
        first_order=first_order,
        expected_status="reject",
        expected_pair=None,
        checks={"assert_no_least_positive_selection": True},
    )
    if any(pair["gn_eligible"] for pair in result["certificate"]["pair_universe"]):
        raise RuntimeError("all-positive case unexpectedly produced a GN eligible pair")
    return result


def _build_result() -> dict[str, Any]:
    start = time.perf_counter()
    routes = _routes()
    cases = [
        _case_baseline(routes),
        _case_zero_cross(routes),
        _case_positive_cross(routes),
        _case_negative_cross(routes),
        _case_all_positive_fail_closed(routes),
    ]
    wall = time.perf_counter() - start
    source_paths = {
        "runner": Path(__file__).resolve(),
        "router": Path(__file__).resolve().with_name("pcqr_v13_gauss_newton_pair_router.py"),
    }
    result: dict[str, Any] = {
        "runner": "pcqr_v13_gnpir_gate_a_cpu_synthetic",
        "claim_boundary": CLAIM_BOUNDARY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": wall,
        "module_order": MODULE_ORDER,
        "construction_identity_hash": CONSTRUCTION_IDENTITY_HASH,
        "fold_identity_hashes": FOLD_IDENTITY_HASHES,
        "probability_rows": PROBABILITY_ROWS,
        "source_hashes": {name: _source_sha256(path) for name, path in source_paths.items()},
        "costs": {
            "model_calls": 0,
            "jvp_calls": 0,
            "materialization_calls": 0,
            "candidate_checkpoint_bytes": 0,
            "checkpoint_bytes": 0,
            "gpu_calls": 0,
        },
        "case_count": len(cases),
        "cases": cases,
    }
    result["self_hash"] = _canonical_hash({key: value for key, value in result.items() if key != "self_hash"})
    return result


def _write_result(result: dict[str, Any], output_root: Path) -> Path:
    target_dir = _timestamp_dir(output_root)
    result_path = target_dir / "result.json"
    result_path.write_bytes(_canonical_json_bytes(result) + b"\n")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure CPU synthetic PCQR-V13 GNPIR Gate-A algebra checks.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root; must resolve under code/.")
    args = parser.parse_args()
    output_root = _ensure_code_output_root(args.output_dir)
    result = _build_result()
    path = _write_result(result, output_root)
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
