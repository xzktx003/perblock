#!/usr/bin/env python3
"""Run pure CPU PCQR-V15 anytime Fisher-Gram Gate-A synthetic checks."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    ModuleRouteIdentity,
    build_fold_logit_response,
    ce_logit_hessian_bilinear,
    fold_response_manifest_hash,
    route_identity_universe_hash,
)
from research_propagation.pcqr_v15_anytime_fisher_gram import (
    CLAIM_BOUNDARY,
    FeasibleSet,
    build_anytime_fisher_gram_selection,
    feasible_family_hash,
    probe_stream_hash,
    validate_anytime_fisher_gram_selection,
)


RUNNER_ID = "pcqr_v15_anytime_gram_gate_a_cpu_synthetic"
MODULES = tuple(f"m{index}" for index in range(9))
CONSTRUCTION_ID = hashlib.sha256(b"v15-gate-a-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v15-gate-a-runner-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
SEED = 202615
DELTA = 0.10
DEFAULT_OUTPUT_ROOT = Path("code/research_propagation/results/pcqr_v15_anytime_gram_gate_a")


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
        ModuleRouteIdentity(
            module_name=name,
            route_certificate_hash=_sha(f"v15-gate-a-route-{name}"),
            projected_step_hash=_sha(f"v15-gate-a-projected-step-{name}"),
        )
        for name in MODULES
    )


def _zero_rows() -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(0.0 for _ in row) for row in PROB_ROWS)


def _base_responses() -> dict[str, tuple[tuple[float, ...], ...]]:
    return {
        "m0": ((1.0, 0.0, -1.0), (0.5, 0.0, -0.5)),
        "m1": ((-1.0, 0.0, 1.0), (-0.5, 0.0, 0.5)),
        "m2": ((0.0, 1.0, -1.0), (0.0, 0.5, -0.5)),
        "m3": ((0.5, -0.5, 0.0), (0.25, -0.25, 0.0)),
        "m4": ((0.4, -0.1, -0.3), (0.2, -0.05, -0.15)),
        "m5": ((-0.3, 0.4, -0.1), (-0.15, 0.2, -0.05)),
        "m6": ((0.2, -0.4, 0.2), (0.1, -0.2, 0.1)),
        "m7": ((-0.2, -0.1, 0.3), (-0.1, -0.05, 0.15)),
        "m8": ((0.1, 0.2, -0.3), (0.05, 0.1, -0.15)),
    }


def _all_k3_binary_sets() -> tuple[FeasibleSet, ...]:
    out: list[FeasibleSet] = []
    for combo in itertools.combinations(MODULES, 3):
        weights = tuple(1.0 if name in combo else 0.0 for name in MODULES)
        out.append(FeasibleSet(set_id="set_" + "_".join(combo), weights=weights))
    return tuple(out)


def _folds(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    responses: Mapping[str, tuple[tuple[float, ...], ...]] | None = None,
    terminals: Mapping[str, float] | None = None,
) -> dict[str, tuple[FoldLogitResponse, ...]]:
    response_rows = {name: _zero_rows() for name in MODULES} if responses is None else dict(responses)
    terminal_deltas = {name: -1.0 for name in MODULES} if terminals is None else dict(terminals)
    out: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for route in routes:
        rows: list[FoldLogitResponse] = []
        for fold_index in range(3):
            rows.append(
                build_fold_logit_response(
                    module_name=route.module_name,
                    fold_index=fold_index,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold_index],
                    probability_rows=PROB_ROWS,
                    response_rows=response_rows[route.module_name],
                    reconstruction_first_order_delta=0.0,
                    terminal_first_order_delta=terminal_deltas[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _fixture_hash(
    *,
    name: str,
    routes: tuple[ModuleRouteIdentity, ...],
    folds: Mapping[str, tuple[FoldLogitResponse, ...]],
    feasible_sets: tuple[FeasibleSet, ...],
    checkpoints: tuple[int, ...],
    include_exact: bool,
) -> str:
    return _canonical_hash(
        {
            "name": name,
            "module_order": MODULES,
            "route_identities": tuple(dataclasses.asdict(route) for route in routes),
            "fold_response_manifest_hash": fold_response_manifest_hash(folds),
            "feasible_family_hash": feasible_family_hash(feasible_sets),
            "checkpoints": checkpoints,
            "delta": DELTA,
            "probe_seed": SEED,
            "include_exact_quadratic": include_exact,
        }
    )


def _exact_quadratic(
    responses: Mapping[str, tuple[tuple[float, ...], ...]],
    weights: tuple[float, ...],
) -> float:
    combined = []
    for token_index in range(len(PROB_ROWS)):
        row = []
        for vocab_index in range(len(PROB_ROWS[token_index])):
            row.append(
                sum(
                    weight * responses[name][token_index][vocab_index]
                    for weight, name in zip(weights, MODULES, strict=True)
                )
            )
        combined.append(tuple(row))
    return 0.5 * ce_logit_hessian_bilinear(PROB_ROWS, tuple(combined), tuple(combined))


def _additive_control(
    *,
    feasible_sets: tuple[FeasibleSet, ...],
    responses: Mapping[str, tuple[tuple[float, ...], ...]],
    terminals: Mapping[str, float],
) -> dict[str, Any]:
    self_energy = {
        name: 0.5 * ce_logit_hessian_bilinear(PROB_ROWS, responses[name], responses[name])
        for name in MODULES
    }
    scores = {
        item.set_id: sum(
            weight * (terminals[name] + self_energy[name])
            for weight, name in zip(item.weights, MODULES, strict=True)
        )
        for item in feasible_sets
    }
    selected = min(scores, key=lambda key: (scores[key], key))
    return {
        "self_energy_by_module": self_energy,
        "selected_set_id": selected,
        "selected_score": scores[selected],
        "scores_hash": _canonical_hash(scores),
    }


def _exact_coverage_audit(certificate_payload: Mapping[str, Any]) -> dict[str, Any] | None:
    scores = [
        score
        for checkpoint in certificate_payload["checkpoint_certificates"]
        for set_cert in checkpoint["set_certificates"]
        for score in set_cert["fold_scores"]
        if score["exact_quadratic"] is not None and score["exact_quadratic"] > 1e-12
    ]
    if not scores:
        return None
    relative_errors = [abs(score["q_hat"] - score["exact_quadratic"]) / score["exact_quadratic"] for score in scores]
    return {
        "nonzero_exact_fold_set_count": len(scores),
        "max_relative_error": max(relative_errors),
        "mean_relative_error": sum(relative_errors) / len(relative_errors),
        "all_exact_values_inside_simultaneous_ci": all(
            score["q_ci_lower"] <= score["exact_quadratic"] <= score["q_ci_upper"]
            for score in scores
        ),
    }


def _case_summary(certificate_payload: Mapping[str, Any], *, max_probe_count: int) -> dict[str, Any]:
    checkpoints = certificate_payload["checkpoint_certificates"]
    return {
        "status": certificate_payload["status"],
        "failure": certificate_payload["failure"],
        "selected_set_id": certificate_payload["selected_set_id"],
        "selected_set_hash": certificate_payload["selected_set_hash"],
        "stop_probe_count": certificate_payload["stop_probe_count"],
        "max_probe_count": max_probe_count,
        "generated_probe_tensors": certificate_payload["generated_probe_tensors"],
        "generated_probe_scalar_values": certificate_payload["generated_probe_scalar_values"],
        "consumed_probe_bytes_hash": certificate_payload["consumed_probe_bytes_hash"],
        "checkpoint_count": len(checkpoints),
        "checkpoint_statuses": [[item["probe_count"], item["status"], item["failure"]] for item in checkpoints],
        "dimension_bounds": [item["dimension_bound"] for item in checkpoints],
    }


def _build_case(
    *,
    name: str,
    routes: tuple[ModuleRouteIdentity, ...],
    feasible_sets: tuple[FeasibleSet, ...],
    folds: dict[str, tuple[FoldLogitResponse, ...]],
    checkpoints: tuple[int, ...],
    expected_status: str,
    expected_selected_set_id: str | None,
    include_exact: bool = False,
    additive_control: dict[str, Any] | None = None,
    extra_checks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    route_hash = route_identity_universe_hash(routes)
    response_hash = fold_response_manifest_hash(folds)
    family_hash = feasible_family_hash(feasible_sets)
    stream_hash = probe_stream_hash(
        seed=SEED,
        fold_count=3,
        max_probe_count=checkpoints[-1],
        token_count=len(PROB_ROWS),
        vocab_size=len(PROB_ROWS[0]),
    )
    cert = build_anytime_fisher_gram_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        feasible_sets=feasible_sets,
        checkpoints=checkpoints,
        delta=DELTA,
        probe_seed=SEED,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_feasible_family_hash=family_hash,
        expected_probe_stream_hash=stream_hash,
        include_exact_quadratic=include_exact,
    )
    validate_anytime_fisher_gram_selection(
        cert,
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        feasible_sets=feasible_sets,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )
    if cert.status != expected_status or cert.selected_set_id != expected_selected_set_id:
        raise RuntimeError(
            f"{name}: expected {(expected_status, expected_selected_set_id)}, "
            f"got {(cert.status, cert.selected_set_id)}"
        )
    certificate_payload = dataclasses.asdict(cert)
    exact_audit = _exact_coverage_audit(certificate_payload)
    if include_exact:
        if exact_audit is None or exact_audit["nonzero_exact_fold_set_count"] <= 0:
            raise RuntimeError(f"{name}: exact coverage audit requires nonzero exact quadratics")
        if not exact_audit["all_exact_values_inside_simultaneous_ci"]:
            raise RuntimeError(f"{name}: exact quadratic escaped simultaneous interval")
    return {
        "name": name,
        "input_fixture_hash": _fixture_hash(
            name=name,
            routes=routes,
            folds=folds,
            feasible_sets=feasible_sets,
            checkpoints=checkpoints,
            include_exact=include_exact,
        ),
        "route_identity_universe_hash": route_hash,
        "fold_response_manifest_hash": response_hash,
        "feasible_family_hash": family_hash,
        "probe_stream_hash": stream_hash,
        "checkpoints": checkpoints,
        "delta": DELTA,
        "include_exact_quadratic": include_exact,
        "certificate": certificate_payload,
        "summary": _case_summary(certificate_payload, max_probe_count=checkpoints[-1]),
        "exact_coverage_audit": exact_audit,
        "additive_control": additive_control,
        "checks": {} if extra_checks is None else extra_checks,
    }


def _interaction_fixture() -> tuple[dict[str, tuple[tuple[float, ...], ...]], dict[str, float], dict[str, Any]]:
    zero = _zero_rows()
    base = _base_responses()["m0"]
    opposite = tuple(tuple(-value for value in row) for row in base)
    responses = {name: zero for name in MODULES}
    responses.update({"m0": base, "m1": opposite})
    terminals = {
        "m0": -0.70,
        "m1": 0.0,
        "m2": -0.20,
        "m3": 0.0,
        "m4": 0.10,
        "m5": 0.20,
        "m6": 0.30,
        "m7": 0.40,
        "m8": 0.50,
    }
    exact_scores = {
        item.set_id: sum(weight * terminals[name] for weight, name in zip(item.weights, MODULES, strict=True))
        + _exact_quadratic(responses, item.weights)
        for item in _all_k3_binary_sets()
    }
    return responses, terminals, {"full_exact_argmin_set_id": min(exact_scores, key=lambda key: (exact_scores[key], key))}


def _build_result() -> dict[str, Any]:
    start = time.perf_counter()
    routes = _routes()
    feasible_sets = _all_k3_binary_sets()
    family_hash = feasible_family_hash(feasible_sets)

    interaction_responses, interaction_terms, interaction_checks = _interaction_fixture()
    interaction_additive = _additive_control(
        feasible_sets=feasible_sets,
        responses=interaction_responses,
        terminals=interaction_terms,
    )

    separated_terms = {name: float(index) for index, name in enumerate(MODULES)}
    separated_terms.update({"m0": -10.0, "m1": -9.0, "m2": -8.0})
    ambiguous_terms = {name: -1.0 for name in MODULES}
    reject_terms = {name: 1.0 for name in MODULES}

    cases = [
        _build_case(
            name="nonzero_exact_coverage_all_84_k3_sets",
            routes=routes,
            feasible_sets=feasible_sets,
            folds=_folds(routes, responses=_base_responses(), terminals={name: -100.0 for name in MODULES}),
            checkpoints=(8192,),
            expected_status="selected",
            expected_selected_set_id="set_m4_m5_m7",
            include_exact=True,
            extra_checks={
                "all_binary_k3_sets_preregistered": True,
                "expected_feasible_set_count": 84,
                "module_count_dimension_bound": 9,
            },
        ),
        _build_case(
            name="interaction_selects_canceling_trio_additive_control_differs",
            routes=routes,
            feasible_sets=feasible_sets,
            folds=_folds(routes, responses=interaction_responses, terminals=interaction_terms),
            checkpoints=(8192,),
            expected_status="selected",
            expected_selected_set_id="set_m0_m1_m2",
            include_exact=True,
            additive_control=interaction_additive,
            extra_checks={
                **interaction_checks,
                "expected_additive_selected_set_id": "set_m0_m2_m3",
                "full_gram_selected_differs_from_additive_control": True,
            },
        ),
        _build_case(
            name="separated_first_checkpoint_early_stop",
            routes=routes,
            feasible_sets=feasible_sets,
            folds=_folds(routes, terminals=separated_terms),
            checkpoints=(64, 128, 256),
            expected_status="selected",
            expected_selected_set_id="set_m0_m1_m2",
            extra_checks={"assert_generated_probes_less_than_max": True},
        ),
        _build_case(
            name="ambiguous_to_max_inconclusive",
            routes=routes,
            feasible_sets=feasible_sets,
            folds=_folds(routes, terminals=ambiguous_terms),
            checkpoints=(64, 128, 256),
            expected_status="inconclusive",
            expected_selected_set_id=None,
        ),
        _build_case(
            name="all_positive_certified_reject",
            routes=routes,
            feasible_sets=feasible_sets,
            folds=_folds(routes, terminals=reject_terms),
            checkpoints=(64, 128, 256),
            expected_status="reject",
            expected_selected_set_id=None,
        ),
    ]
    if interaction_additive["selected_set_id"] != "set_m0_m2_m3":
        raise RuntimeError("interaction additive control did not select expected different trio")
    early_summary = cases[2]["summary"]
    if early_summary["generated_probe_tensors"] >= early_summary["max_probe_count"] * 3:
        raise RuntimeError("early stop did not consume fewer probes than max")

    source_paths = {
        "runner": Path(__file__).resolve(),
        "anytime_fisher_gram_core": Path(__file__).resolve().with_name("pcqr_v15_anytime_fisher_gram.py"),
        "v13_router": Path(__file__).resolve().with_name("pcqr_v13_gauss_newton_pair_router.py"),
    }
    result: dict[str, Any] = {
        "runner": RUNNER_ID,
        "claim_boundary": CLAIM_BOUNDARY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": time.perf_counter() - start,
        "source_hashes": {name: _source_sha256(path) for name, path in source_paths.items()},
        "module_order": MODULES,
        "construction_identity_hash": CONSTRUCTION_ID,
        "fold_identity_hashes": FOLD_IDS,
        "probe_seed": SEED,
        "delta": DELTA,
        "feasible_family_hash": family_hash,
        "feasible_set_count": len(feasible_sets),
        "confidence_family_audit": {
            "all_binary_k3_set_count": len(feasible_sets),
            "dimension_bound": len(MODULES),
            "checkpoint_dimension_bounds": [
                bound
                for case in cases
                for bound in case["summary"]["dimension_bounds"]
            ],
            "confidence_bound_uses_feasible_set_count": False,
            "confidence_bound_uses_dimension_count": True,
        },
        "costs": {
            "gpu_calls": 0,
            "candidate_materialization_calls": sum(case["certificate"]["candidate_materialization_calls"] for case in cases),
            "candidate_checkpoint_bytes": sum(case["certificate"]["candidate_checkpoint_bytes"] for case in cases),
            "generated_probe_tensors": sum(case["summary"]["generated_probe_tensors"] for case in cases),
            "generated_probe_scalar_values": sum(case["summary"]["generated_probe_scalar_values"] for case in cases),
            "gram_state_bytes_peak": max(case["certificate"]["gram_state_bytes"] for case in cases),
            "peak_probe_bytes": max(case["certificate"]["peak_probe_bytes"] for case in cases),
        },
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
    parser = argparse.ArgumentParser(description="Run pure CPU PCQR-V15 anytime Fisher-Gram Gate-A synthetic checks.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root; must resolve under code/.")
    args = parser.parse_args()
    output_root = _ensure_code_output_root(args.output_dir)
    result = _build_result()
    path = _write_result(result, output_root)
    print(json.dumps({"result_path": str(path), "self_hash": result["self_hash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
