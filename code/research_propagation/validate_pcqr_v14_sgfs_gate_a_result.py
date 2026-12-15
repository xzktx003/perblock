#!/usr/bin/env python3
"""Validate PCQR-V14 SGFS Gate-A CPU runner receipts."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v14_shared_gaussian_fisher_sketch import (
    CLAIM_BOUNDARY,
    FoldPairSketchScore,
    SharedGaussianFisherSketchCertificate,
    SketchPairCertificate,
    build_sgfs_selection,
    generate_probe_tensor,
    sketch_certificate_hash,
    sketch_pair_hash,
    tensor_hash,
    validate_sgfs_selection,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"v14-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v14-runner-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
SEED = 1234
ALPHA = 0.10
EXPECTED_RUNNER = "pcqr_v14_sgfs_gate_a_cpu_synthetic"
EXPECTED_COSTS = {"gpu_calls": 0, "materialization_calls": 0, "candidate_checkpoint_bytes": 0, "checkpoint_bytes": 0}
EXPECTED_CASES: tuple[tuple[str, str, tuple[str, str] | None, str | None, int, bool], ...] = (
    ("large_r_covariance_fixture", "inconclusive", None, "winner_ci_overlaps_competitor", 4096, True),
    ("separated_selected", "selected", ("m0", "m1"), None, 128, False),
    ("overlapping_inconclusive", "inconclusive", None, "winner_ci_overlaps_competitor", 128, False),
    ("all_positive_reject", "reject", None, "no_gn_eligible_pair", 128, False),
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    paths = {
        "runner": root / "run_pcqr_v14_sgfs_gate_a.py",
        "sgfs": root / "pcqr_v14_shared_gaussian_fisher_sketch.py",
        "v13_router": root / "pcqr_v13_gauss_newton_pair_router.py",
    }
    return {name: _source_sha256(path) for name, path in paths.items()}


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


def _probe_hash(probe_count: int) -> str:
    return tensor_hash(generate_probe_tensor(seed=SEED, fold_count=3, probe_count=probe_count, token_count=2, vocab_size=3))


def _case_folds(name: str, routes: tuple[ModuleRouteIdentity, ...]) -> dict[str, tuple[FoldLogitResponse, ...]]:
    if name == "large_r_covariance_fixture":
        return _folds(routes, responses=_response_rows(), terminals={module: -3.0 for module in MODULES})
    if name == "separated_selected":
        terminals = {module: -1.0 for module in MODULES}
        terminals.update({"m0": -10.0, "m1": -10.0})
        return _folds(routes, terminals=terminals)
    if name == "overlapping_inconclusive":
        return _folds(routes, terminals={module: -1.0 for module in MODULES})
    if name == "all_positive_reject":
        return _folds(routes, terminals={module: 1.0 for module in MODULES})
    raise ValueError(f"unknown V14 SGFS case {name}")


def _certificate_from_dict(payload: Mapping[str, Any]) -> SharedGaussianFisherSketchCertificate:
    pairs = []
    for pair_payload in payload["pair_universe"]:
        scores = tuple(FoldPairSketchScore(**score) for score in pair_payload["fold_scores"])
        pair_data = dict(pair_payload)
        pair_data["pair_modules"] = tuple(pair_data["pair_modules"])
        pair_data["route_certificate_hashes"] = tuple(pair_data["route_certificate_hashes"])
        pair_data["projected_step_hashes"] = tuple(pair_data["projected_step_hashes"])
        pair_data["fold_scores"] = scores
        pairs.append(SketchPairCertificate(**pair_data))
    selected_pair = None
    if payload["selected_pair"] is not None:
        selected_pair = next(pair for pair in pairs if pair.pair_hash == payload["selected_pair_hash"])
    data = dict(payload)
    data["module_order"] = tuple(data["module_order"])
    data["fold_identity_hashes"] = tuple(data["fold_identity_hashes"])
    data["pair_universe"] = tuple(pairs)
    data["selected_pair"] = selected_pair
    return SharedGaussianFisherSketchCertificate(**data)


def _covariance_audit(certificate: SharedGaussianFisherSketchCertificate) -> dict[str, Any] | None:
    scores = [
        score
        for pair in certificate.pair_universe
        for score in pair.fold_scores
        if score.exact_quadratic is not None and score.exact_quadratic > 1e-12
    ]
    if not scores:
        return None
    relative_errors = [abs(score.q_hat - score.exact_quadratic) / score.exact_quadratic for score in scores if score.exact_quadratic is not None]
    return {
        "nonzero_pair_fold_count": len(scores),
        "max_relative_error": max(relative_errors),
        "mean_relative_error": sum(relative_errors) / len(relative_errors),
        "all_exact_values_inside_simultaneous_ci": all(
            score.q_ci_lower <= score.exact_quadratic <= score.q_ci_upper
            for score in scores
            if score.exact_quadratic is not None
        ),
    }


def _expected_case(name: str, probe_count: int, include_exact: bool) -> tuple[SharedGaussianFisherSketchCertificate, dict[str, Any], str, str]:
    routes = _routes()
    folds = _case_folds(name, routes)
    route_hash = route_identity_universe_hash(routes)
    response_hash = fold_response_manifest_hash(folds)
    certificate = build_sgfs_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        probe_seed=SEED,
        probe_count=probe_count,
        alpha=ALPHA,
        expected_probe_tensor_hash=_probe_hash(probe_count),
        include_exact_quadratic=include_exact,
    )
    return certificate, folds, route_hash, response_hash


def _validate_case(case_payload: Mapping[str, Any], expected_meta: tuple[str, str, tuple[str, str] | None, str | None, int, bool]) -> None:
    name, status, selected_pair, failure, probe_count, include_exact = expected_meta
    if case_payload.get("name") != name:
        raise ValueError("case order/name mismatch")
    expected_cert, folds, route_hash, response_hash = _expected_case(name, probe_count, include_exact)
    if case_payload.get("route_identity_universe_hash") != route_hash:
        raise ValueError(f"{name} route identity hash mismatch")
    if case_payload.get("fold_response_manifest_hash") != response_hash:
        raise ValueError(f"{name} fold response manifest hash mismatch")
    if case_payload.get("probe_tensor_hash") != _probe_hash(probe_count):
        raise ValueError(f"{name} probe tensor hash mismatch")
    receipt_cert = _certificate_from_dict(case_payload["certificate"])
    validate_sgfs_selection(
        receipt_cert,
        module_order=MODULES,
        routes=_routes(),
        fold_responses=folds,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_probe_tensor_hash=_probe_hash(probe_count),
    )
    if receipt_cert != expected_cert:
        raise ValueError(f"{name} certificate differs from rebuilt certificate")
    if receipt_cert.status != status or receipt_cert.failure != failure:
        raise ValueError(f"{name} status/failure mismatch")
    actual_pair = None if receipt_cert.selected_pair is None else receipt_cert.selected_pair.pair_modules
    if actual_pair != selected_pair:
        raise ValueError(f"{name} selected pair mismatch")
    expected_audit = _covariance_audit(expected_cert)
    if case_payload.get("covariance_audit") != expected_audit:
        raise ValueError(f"{name} covariance audit mismatch")
    if include_exact:
        if expected_audit is None:
            raise ValueError("large-R covariance audit missing")
        if expected_audit["nonzero_pair_fold_count"] <= 0:
            raise ValueError("large-R covariance audit nonzero count mismatch")
        if expected_audit["max_relative_error"] >= 0.08:
            raise ValueError("large-R covariance audit max relative error failed")
        if not expected_audit["all_exact_values_inside_simultaneous_ci"]:
            raise ValueError("large-R covariance audit CI coverage failed")


def validate_v14_sgfs_gate_a_result(result: Mapping[str, Any]) -> None:
    if result.get("runner") != EXPECTED_RUNNER:
        raise ValueError("runner identity mismatch")
    if result.get("claim_boundary") != CLAIM_BOUNDARY:
        raise ValueError("claim boundary mismatch")
    if tuple(result.get("module_order", ())) != MODULES:
        raise ValueError("module order mismatch")
    if result.get("construction_identity_hash") != CONSTRUCTION_ID:
        raise ValueError("construction identity mismatch")
    if tuple(result.get("fold_identity_hashes", ())) != FOLD_IDS:
        raise ValueError("fold identity mismatch")
    if result.get("probe_seed") != SEED or result.get("alpha") != ALPHA:
        raise ValueError("probe seed or alpha mismatch")
    if result.get("costs") != EXPECTED_COSTS:
        raise ValueError("costs mismatch")
    if result.get("source_hashes") != expected_source_hashes():
        raise ValueError("source hashes mismatch")
    unsigned = dict(result)
    observed_self_hash = unsigned.get("self_hash")
    unsigned["self_hash"] = ""
    if observed_self_hash != canonical_hash(unsigned):
        raise ValueError("result self_hash mismatch")
    cases = result.get("cases")
    if not isinstance(cases, list) or len(cases) != len(EXPECTED_CASES):
        raise ValueError("case count mismatch")
    for payload, expected_meta in zip(cases, EXPECTED_CASES, strict=True):
        if not isinstance(payload, Mapping):
            raise ValueError("case payload must be object")
        _validate_case(payload, expected_meta)


def validate_v14_sgfs_gate_a_result_file(path: str | Path) -> None:
    validate_v14_sgfs_gate_a_result(json.loads(Path(path).read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a PCQR-V14 SGFS Gate-A result.json receipt.")
    parser.add_argument("result_json", type=Path)
    args = parser.parse_args()
    validate_v14_sgfs_gate_a_result_file(args.result_json)
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
