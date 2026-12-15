#!/usr/bin/env python3
"""Run pure CPU PCQR-V14 SGFS Gate-A synthetic checks."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v14_shared_gaussian_fisher_sketch import (
    CLAIM_BOUNDARY,
    build_sgfs_selection,
    generate_probe_tensor,
    tensor_hash,
    validate_sgfs_selection,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"v14-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v14-runner-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
SEED = 1234
ALPHA = 0.10
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_v14_sgfs_gate_a")


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_code_output_root(output_dir: Path) -> Path:
    resolved = output_dir.resolve()
    code_root = Path("code").resolve()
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
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"v14-route-{name}"), projected_step_hash=_sha(f"v14-step-{name}"))
        for name in MODULES
    )


def _zero_rows() -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(0.0 for _ in row) for row in PROB_ROWS)


def _response_rows() -> dict[str, tuple[tuple[float, ...], ...]]:
    return {
        "m0": ((1.0, 0.0, -1.0), (0.5, 0.0, -0.5)),
        "m1": ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 0.5, -0.5)),
        "m3": ((0.5, -0.5, 0.0), (0.25, -0.25, 0.0)),
        "m4": _zero_rows(),
        "m5": _zero_rows(),
        "m6": _zero_rows(),
    }


def _folds(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    responses: dict[str, tuple[tuple[float, ...], ...]] | None = None,
    terminals: dict[str, float] | None = None,
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    responses = {name: _zero_rows() for name in MODULES} if responses is None else responses
    terminals = {name: -1.0 for name in MODULES} if terminals is None else terminals
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows = []
        for fold in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    probability_rows=PROB_ROWS,
                    response_rows=responses[route.module_name],
                    reconstruction_first_order_delta=0.0,
                    terminal_first_order_delta=terminals[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _probe_hash(r: int) -> str:
    return tensor_hash(generate_probe_tensor(seed=SEED, fold_count=3, probe_count=r, token_count=2, vocab_size=3))


def _build_case(
    *,
    name: str,
    routes: tuple[ModuleRouteIdentity, ...],
    folds: dict[str, tuple[FoldLogitResponse, ...]],
    r: int,
    expected_status: str,
    expected_pair: tuple[str, str] | None,
    include_exact: bool = False,
) -> dict[str, Any]:
    route_hash = route_identity_universe_hash(routes)
    response_hash = fold_response_manifest_hash(folds)
    cert = build_sgfs_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        probe_seed=SEED,
        probe_count=r,
        alpha=ALPHA,
        expected_probe_tensor_hash=_probe_hash(r),
        include_exact_quadratic=include_exact,
    )
    validate_sgfs_selection(
        cert,
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_probe_tensor_hash=_probe_hash(r),
    )
    selected_pair = None if cert.selected_pair is None else cert.selected_pair.pair_modules
    if cert.status != expected_status or selected_pair != expected_pair:
        raise RuntimeError(f"{name}: expected {(expected_status, expected_pair)}, got {(cert.status, selected_pair)}")
    covariance_audit = None
    if include_exact:
        nonzero_scores = [
            score
            for pair in cert.pair_universe
            for score in pair.fold_scores
            if score.exact_quadratic is not None and score.exact_quadratic > 1e-12
        ]
        if not nonzero_scores:
            raise RuntimeError("exact covariance audit requires nonzero pair quadratics")
        relative_errors = [
            abs(score.q_hat - score.exact_quadratic) / score.exact_quadratic
            for score in nonzero_scores
            if score.exact_quadratic is not None
        ]
        covariance_audit = {
            "nonzero_pair_fold_count": len(nonzero_scores),
            "max_relative_error": max(relative_errors),
            "mean_relative_error": sum(relative_errors) / len(relative_errors),
            "all_exact_values_inside_simultaneous_ci": all(
                score.q_ci_lower <= score.exact_quadratic <= score.q_ci_upper
                for score in nonzero_scores
                if score.exact_quadratic is not None
            ),
        }
        if covariance_audit["max_relative_error"] >= 0.08 or not covariance_audit["all_exact_values_inside_simultaneous_ci"]:
            raise RuntimeError("large-R covariance audit failed")
    return {
        "name": name,
        "route_identity_universe_hash": route_hash,
        "fold_response_manifest_hash": response_hash,
        "probe_tensor_hash": cert.probe_tensor_hash,
        "certificate": dataclasses.asdict(cert),
        "covariance_audit": covariance_audit,
    }


def _build_result() -> dict[str, Any]:
    start = time.perf_counter()
    routes = _routes()
    selected_terms = {name: -1.0 for name in MODULES}
    selected_terms.update({"m0": -10.0, "m1": -10.0})
    cases = [
        _build_case(name="large_r_covariance_fixture", routes=routes, folds=_folds(routes, responses=_response_rows(), terminals={name: -3.0 for name in MODULES}), r=4096, expected_status="inconclusive", expected_pair=None, include_exact=True),
        _build_case(name="separated_selected", routes=routes, folds=_folds(routes, terminals=selected_terms), r=128, expected_status="selected", expected_pair=("m0", "m1")),
        _build_case(name="overlapping_inconclusive", routes=routes, folds=_folds(routes, terminals={name: -1.0 for name in MODULES}), r=128, expected_status="inconclusive", expected_pair=None),
        _build_case(name="all_positive_reject", routes=routes, folds=_folds(routes, terminals={name: 1.0 for name in MODULES}), r=128, expected_status="reject", expected_pair=None),
    ]
    source_paths = {
        "runner": Path(__file__).resolve(),
        "sgfs": Path(__file__).resolve().with_name("pcqr_v14_shared_gaussian_fisher_sketch.py"),
        "v13_router": Path(__file__).resolve().with_name("pcqr_v13_gauss_newton_pair_router.py"),
    }
    result: dict[str, Any] = {
        "runner": "pcqr_v14_sgfs_gate_a_cpu_synthetic",
        "claim_boundary": CLAIM_BOUNDARY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter() - start,
        "source_hashes": {name: _source_sha256(path) for name, path in source_paths.items()},
        "module_order": MODULES,
        "construction_identity_hash": CONSTRUCTION_ID,
        "fold_identity_hashes": FOLD_IDS,
        "probe_seed": SEED,
        "alpha": ALPHA,
        "costs": {"gpu_calls": 0, "materialization_calls": 0, "candidate_checkpoint_bytes": 0, "checkpoint_bytes": 0},
        "cases": cases,
        "self_hash": "",
    }
    result["self_hash"] = _canonical_hash(result)
    return result


def _write_result(result: dict[str, Any], output_root: Path) -> Path:
    target_dir = _timestamp_dir(output_root)
    result_path = target_dir / "result.json"
    result_path.write_bytes(_canonical_json_bytes(result) + b"\n")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pure CPU PCQR-V14 SGFS Gate-A synthetic checks.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root; must resolve under code/.")
    args = parser.parse_args()
    output_root = _ensure_code_output_root(args.output_dir)
    result = _build_result()
    path = _write_result(result, output_root)
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
