#!/usr/bin/env python3
"""Validate PCQR-V15 anytime Fisher-Gram Gate-A CPU runner receipts."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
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
    AnytimeFisherGramCertificate,
    CheckpointCertificate,
    FeasibleSet,
    FoldSetScore,
    SetCertificate,
    anytime_certificate_hash,
    build_anytime_fisher_gram_selection,
    checkpoint_certificate_hash,
    feasible_family_hash,
    probe_stream_hash,
    set_certificate_hash,
    validate_anytime_fisher_gram_selection,
)


EXPECTED_RUNNER = "pcqr_v15_anytime_gram_gate_a_cpu_synthetic"
MODULES = tuple(f"m{index}" for index in range(9))
CONSTRUCTION_ID = hashlib.sha256(b"v15-gate-a-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"v15-gate-a-runner-fold-{index}".encode()).hexdigest() for index in range(3))
PROB_ROWS = ((0.2, 0.3, 0.5), (0.1, 0.4, 0.5))
SEED = 202615
DELTA = 0.10
EXPECTED_CASES: tuple[tuple[str, str, str | None, str | None, tuple[int, ...], bool], ...] = (
    ("nonzero_exact_coverage_all_84_k3_sets", "selected", "set_m4_m5_m7", None, (8192,), True),
    ("interaction_selects_canceling_trio_additive_control_differs", "selected", "set_m0_m1_m2", None, (8192,), True),
    ("separated_first_checkpoint_early_stop", "selected", "set_m0_m1_m2", None, (64, 128, 256), False),
    ("ambiguous_to_max_inconclusive", "inconclusive", None, "max_checkpoint_inconclusive", (64, 128, 256), False),
    ("all_positive_certified_reject", "reject", None, "all_sets_certified_unsafe", (64, 128, 256), False),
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
        "runner": root / "run_pcqr_v15_anytime_gram_gate_a.py",
        "anytime_fisher_gram_core": root / "pcqr_v15_anytime_fisher_gram.py",
        "v13_router": root / "pcqr_v13_gauss_newton_pair_router.py",
    }
    return {name: _source_sha256(path) for name, path in paths.items()}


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
    return tuple(
        FeasibleSet(
            set_id="set_" + "_".join(combo),
            weights=tuple(1.0 if name in combo else 0.0 for name in MODULES),
        )
        for combo in itertools.combinations(MODULES, 3)
    )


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
    return canonical_hash(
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
        "scores_hash": canonical_hash(scores),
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


def _case_fixture(name: str, routes: tuple[ModuleRouteIdentity, ...]) -> tuple[dict[str, tuple[FoldLogitResponse, ...]], dict[str, Any] | None, dict[str, Any]]:
    if name == "nonzero_exact_coverage_all_84_k3_sets":
        return _folds(routes, responses=_base_responses(), terminals={module: -100.0 for module in MODULES}), None, {
            "all_binary_k3_sets_preregistered": True,
            "expected_feasible_set_count": 84,
            "module_count_dimension_bound": 9,
        }
    if name == "interaction_selects_canceling_trio_additive_control_differs":
        responses, terminals, checks = _interaction_fixture()
        additive = _additive_control(feasible_sets=_all_k3_binary_sets(), responses=responses, terminals=terminals)
        return _folds(routes, responses=responses, terminals=terminals), additive, {
            **checks,
            "expected_additive_selected_set_id": "set_m0_m2_m3",
            "full_gram_selected_differs_from_additive_control": True,
        }
    if name == "separated_first_checkpoint_early_stop":
        terminals = {module: float(index) for index, module in enumerate(MODULES)}
        terminals.update({"m0": -10.0, "m1": -9.0, "m2": -8.0})
        return _folds(routes, terminals=terminals), None, {"assert_generated_probes_less_than_max": True}
    if name == "ambiguous_to_max_inconclusive":
        return _folds(routes, terminals={module: -1.0 for module in MODULES}), None, {}
    if name == "all_positive_certified_reject":
        return _folds(routes, terminals={module: 1.0 for module in MODULES}), None, {}
    raise ValueError(f"unknown V15 Gate-A case {name}")


def _certificate_from_dict(payload: Mapping[str, Any]) -> AnytimeFisherGramCertificate:
    checkpoints = []
    for checkpoint_payload in payload["checkpoint_certificates"]:
        set_certs = []
        for set_payload in checkpoint_payload["set_certificates"]:
            fold_scores = tuple(FoldSetScore(**score) for score in set_payload["fold_scores"])
            set_data = dict(set_payload)
            set_data["weights"] = tuple(set_data["weights"])
            set_data["route_certificate_hashes"] = tuple(set_data["route_certificate_hashes"])
            set_data["projected_step_hashes"] = tuple(set_data["projected_step_hashes"])
            set_data["fold_scores"] = fold_scores
            set_certs.append(SetCertificate(**set_data))
        checkpoint_data = dict(checkpoint_payload)
        checkpoint_data["set_certificates"] = tuple(set_certs)
        checkpoints.append(CheckpointCertificate(**checkpoint_data))
    data = dict(payload)
    data["module_order"] = tuple(data["module_order"])
    data["feasible_set_ids"] = tuple(data["feasible_set_ids"])
    data["checkpoints"] = tuple(data["checkpoints"])
    data["fold_identity_hashes"] = tuple(data["fold_identity_hashes"])
    data["checkpoint_certificates"] = tuple(checkpoints)
    return AnytimeFisherGramCertificate(**data)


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


def _expected_case(name: str, checkpoints: tuple[int, ...], include_exact: bool) -> tuple[AnytimeFisherGramCertificate, dict[str, tuple[FoldLogitResponse, ...]], dict[str, Any] | None, dict[str, Any]]:
    routes = _routes()
    feasible_sets = _all_k3_binary_sets()
    folds, additive_control, checks = _case_fixture(name, routes)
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
    certificate = build_anytime_fisher_gram_selection(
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
    return certificate, folds, additive_control, checks


def _validate_case(case_payload: Mapping[str, Any], expected_meta: tuple[str, str, str | None, str | None, tuple[int, ...], bool]) -> None:
    name, status, selected_set_id, failure, checkpoints, include_exact = expected_meta
    if case_payload.get("name") != name:
        raise ValueError("case order/name mismatch")
    routes = _routes()
    feasible_sets = _all_k3_binary_sets()
    expected_cert, folds, expected_additive, expected_checks = _expected_case(name, checkpoints, include_exact)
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
    expected_fixture_hash = _fixture_hash(
        name=name,
        routes=routes,
        folds=folds,
        feasible_sets=feasible_sets,
        checkpoints=checkpoints,
        include_exact=include_exact,
    )
    if case_payload.get("input_fixture_hash") != expected_fixture_hash:
        raise ValueError(f"{name} input fixture hash mismatch")
    if case_payload.get("route_identity_universe_hash") != route_hash:
        raise ValueError(f"{name} route identity hash mismatch")
    if case_payload.get("fold_response_manifest_hash") != response_hash:
        raise ValueError(f"{name} fold response manifest hash mismatch")
    if case_payload.get("feasible_family_hash") != family_hash:
        raise ValueError(f"{name} feasible family hash mismatch")
    if case_payload.get("probe_stream_hash") != stream_hash:
        raise ValueError(f"{name} probe stream hash mismatch")
    if tuple(case_payload.get("checkpoints", ())) != checkpoints or case_payload.get("delta") != DELTA:
        raise ValueError(f"{name} checkpoints/delta mismatch")
    if case_payload.get("include_exact_quadratic") != include_exact:
        raise ValueError(f"{name} include-exact flag mismatch")

    receipt_cert = _certificate_from_dict(case_payload["certificate"])
    validate_anytime_fisher_gram_selection(
        receipt_cert,
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        feasible_sets=feasible_sets,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )
    if receipt_cert != expected_cert:
        raise ValueError(f"{name} certificate differs from rebuilt certificate")
    if receipt_cert.status != status or receipt_cert.failure != failure:
        raise ValueError(f"{name} status/failure mismatch")
    if receipt_cert.selected_set_id != selected_set_id:
        raise ValueError(f"{name} selected set mismatch")
    if receipt_cert.certificate_hash != anytime_certificate_hash(receipt_cert):
        raise ValueError(f"{name} certificate hash mismatch")
    for checkpoint in receipt_cert.checkpoint_certificates:
        if checkpoint.checkpoint_hash != checkpoint_certificate_hash(checkpoint):
            raise ValueError(f"{name} checkpoint hash mismatch")
        if checkpoint.dimension_bound != len(MODULES):
            raise ValueError(f"{name} dimension bound mismatch")
        for set_cert in checkpoint.set_certificates:
            if set_cert.set_hash != set_certificate_hash(set_cert):
                raise ValueError(f"{name} set hash mismatch")

    expected_payload = dataclasses.asdict(expected_cert)
    expected_summary = _case_summary(expected_payload, max_probe_count=checkpoints[-1])
    if case_payload.get("summary") != expected_summary:
        raise ValueError(f"{name} summary/generated count/consumed hash mismatch")
    expected_audit = _exact_coverage_audit(expected_payload)
    if case_payload.get("exact_coverage_audit") != expected_audit:
        raise ValueError(f"{name} exact coverage audit mismatch")
    if include_exact:
        if expected_audit is None or expected_audit["nonzero_exact_fold_set_count"] <= 0:
            raise ValueError(f"{name} exact coverage audit nonzero count mismatch")
        if not expected_audit["all_exact_values_inside_simultaneous_ci"]:
            raise ValueError(f"{name} exact coverage audit CI coverage failed")
    if case_payload.get("additive_control") != expected_additive:
        raise ValueError(f"{name} additive control mismatch")
    if case_payload.get("checks") != expected_checks:
        raise ValueError(f"{name} checks mismatch")
    if name == "interaction_selects_canceling_trio_additive_control_differs":
        if expected_additive is None or expected_additive["selected_set_id"] == receipt_cert.selected_set_id:
            raise ValueError(f"{name} additive control did not differ")
    if name == "separated_first_checkpoint_early_stop":
        if receipt_cert.generated_probe_tensors >= checkpoints[-1] * 3:
            raise ValueError(f"{name} did not early-stop before max checkpoint")


def _expected_costs(cases: list[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "gpu_calls": 0,
        "candidate_materialization_calls": sum(case["certificate"]["candidate_materialization_calls"] for case in cases),
        "candidate_checkpoint_bytes": sum(case["certificate"]["candidate_checkpoint_bytes"] for case in cases),
        "generated_probe_tensors": sum(case["summary"]["generated_probe_tensors"] for case in cases),
        "generated_probe_scalar_values": sum(case["summary"]["generated_probe_scalar_values"] for case in cases),
        "gram_state_bytes_peak": max(case["certificate"]["gram_state_bytes"] for case in cases),
        "peak_probe_bytes": max(case["certificate"]["peak_probe_bytes"] for case in cases),
    }


def validate_v15_anytime_gram_gate_a_result(result: Mapping[str, Any]) -> None:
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
    if result.get("probe_seed") != SEED or result.get("delta") != DELTA:
        raise ValueError("probe seed or delta mismatch")
    feasible_sets = _all_k3_binary_sets()
    if result.get("feasible_family_hash") != feasible_family_hash(feasible_sets):
        raise ValueError("top-level feasible family hash mismatch")
    if result.get("feasible_set_count") != 84:
        raise ValueError("top-level feasible set count mismatch")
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
    if result.get("costs") != _expected_costs(cases):
        raise ValueError("costs mismatch")
    checkpoint_dimension_bounds = [
        bound
        for case in cases
        for bound in case["summary"]["dimension_bounds"]
    ]
    expected_confidence_audit: dict[str, Any] = {
        "all_binary_k3_set_count": 84,
        "dimension_bound": 9,
        "checkpoint_dimension_bounds": checkpoint_dimension_bounds,
        "confidence_bound_uses_feasible_set_count": False,
        "confidence_bound_uses_dimension_count": True,
    }
    if result.get("confidence_family_audit") != expected_confidence_audit:
        raise ValueError("confidence family audit mismatch")
    if 84 in checkpoint_dimension_bounds:
        raise ValueError("confidence family audit incorrectly contains feasible-set count as a dimension bound")

    for payload, expected_meta in zip(cases, EXPECTED_CASES, strict=True):
        if not isinstance(payload, Mapping):
            raise ValueError("case payload must be object")
        _validate_case(payload, expected_meta)


def validate_v15_anytime_gram_gate_a_result_file(path: str | Path) -> None:
    validate_v15_anytime_gram_gate_a_result(json.loads(Path(path).read_text()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a PCQR-V15 anytime Fisher-Gram Gate-A result.json receipt.")
    parser.add_argument("result_json", type=Path)
    args = parser.parse_args()
    validate_v15_anytime_gram_gate_a_result_file(args.result_json)
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
