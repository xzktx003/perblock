#!/usr/bin/env python3
"""Validate PCQR-V13 suffix-JVP Gate-B CPU runner receipts.

The validator independently rebuilds the frozen toy suffix inputs, source
manifest, JVP/finite-difference identities, and V13 GNPIR pair selection.  It
does not trust locally re-signed nested certificates or a re-signed top-level
receipt: every identity is recomputed from the current source tree and frozen
toy inputs.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch

from research_propagation.pcqr_v13_gauss_newton_pair_router import (
    FoldLogitResponse,
    GaussNewtonPairSelectionCertificate,
    ModuleRouteIdentity,
    build_fold_logit_response,
    build_gauss_newton_pair_selection,
    build_pair_gate_manifest,
    fold_response_manifest_hash,
    route_identity_universe_hash,
    validate_gauss_newton_pair_selection,
)
from research_propagation.pcqr_v13_suffix_jvp import (
    CLAIM_BOUNDARY,
    SuffixJVPCertificate,
    build_suffix_jvp_certificate,
    default_toy_suffix_parameters,
    manifest_hash_from_parts,
    tensor_sha256,
    tensor_to_rows,
    tensors_to_probability_rows,
    toy_model_hash,
    toy_suffix_forward,
    validate_suffix_jvp_certificate,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"suffix-jvp-runner-construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"suffix-jvp-runner-fold-{index}".encode()).hexdigest() for index in range(3))
SOURCE_BINDING_LABEL = "pcqr_v13_suffix_jvp_gate_b_source_manifest_v1"
EXPECTED_RUNNER = "pcqr_v13_suffix_jvp_gate_b_cpu_synthetic"
EXPECTED_GATE_SCOPE = "CPU float64 source/algebra validation; not a real-model quality result"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _source_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hidden() -> torch.Tensor:
    return torch.tensor([[0.2, -0.1, 0.3, 0.5], [-0.4, 0.1, 0.0, 0.2]], dtype=torch.float64)


def _tangent(scale: float = 1.0) -> torch.Tensor:
    return scale * torch.tensor([[0.05, -0.02, 0.01, 0.04], [-0.03, 0.02, 0.06, -0.01]], dtype=torch.float64)


def _hook_tangent() -> torch.Tensor:
    return torch.tensor([[0.01, -0.03, 0.02, 0.00], [0.04, 0.00, -0.02, 0.01]], dtype=torch.float64)


def _routes() -> tuple[ModuleRouteIdentity, ...]:
    return tuple(
        ModuleRouteIdentity(module_name=name, route_certificate_hash=_sha(f"suffix-route-{name}"), projected_step_hash=_sha(f"suffix-step-{name}"))
        for name in MODULES
    )


def _all_pairs() -> tuple[tuple[str, str], ...]:
    return tuple((lhs, rhs) for left, lhs in enumerate(MODULES) for rhs in MODULES[left + 1 :])


def _source_paths() -> dict[str, Path]:
    root = Path(__file__).resolve().parent
    return {
        "runner": root / "run_pcqr_v13_suffix_jvp_gate_b.py",
        "suffix_jvp": root / "pcqr_v13_suffix_jvp.py",
        "gnpir_router": root / "pcqr_v13_gauss_newton_pair_router.py",
    }


def expected_source_hashes() -> dict[str, str]:
    return {name: _source_sha256(path) for name, path in _source_paths().items()}


def _folds_from_responses(
    routes: tuple[ModuleRouteIdentity, ...],
    *,
    probability_rows: tuple[tuple[float, ...], ...],
    response_rows_by_module: dict[str, tuple[tuple[float, ...], ...]],
    terminal_by_module: dict[str, float],
) -> dict[str, tuple[FoldLogitResponse, ...]]:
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
                    probability_rows=probability_rows,
                    response_rows=response_rows_by_module[route.module_name],
                    reconstruction_first_order_delta=999.0,
                    terminal_first_order_delta=terminal_by_module[route.module_name],
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _dataclass_from_dict(cls: type[Any], payload: Mapping[str, Any]) -> Any:
    return cls(**dict(payload))


def _gn_selection_from_dict(payload: Mapping[str, Any]) -> GaussNewtonPairSelectionCertificate:
    pairs = []
    from research_propagation.pcqr_v13_gauss_newton_pair_router import FoldGaussNewtonPairScore, GaussNewtonPairCertificate

    for pair_payload in payload["pair_universe"]:
        fold_scores = tuple(FoldGaussNewtonPairScore(**score) for score in pair_payload["fold_scores"])
        pair_data = dict(pair_payload)
        pair_data["pair_modules"] = tuple(pair_data["pair_modules"])
        pair_data["route_certificate_hashes"] = tuple(pair_data["route_certificate_hashes"])
        pair_data["projected_step_hashes"] = tuple(pair_data["projected_step_hashes"])
        pair_data["fold_scores"] = fold_scores
        pairs.append(GaussNewtonPairCertificate(**pair_data))
    selected_pair = None
    if payload["selected_pair"] is not None:
        try:
            selected_index = next(index for index, pair in enumerate(pairs) if pair.pair_hash == payload["selected_pair_hash"])
        except StopIteration as exc:
            raise ValueError("selected pair hash is missing from pair universe") from exc
        selected_pair = pairs[selected_index]
    data = dict(payload)
    data["module_order"] = tuple(data["module_order"])
    data["fold_identity_hashes"] = tuple(data["fold_identity_hashes"])
    data["pair_universe"] = tuple(pairs)
    data["selected_pair"] = selected_pair
    return GaussNewtonPairSelectionCertificate(**data)


@dataclasses.dataclass(frozen=True)
class ExpectedReceipt:
    source_hashes: dict[str, str]
    source_manifest_hash: str
    source_hash: str
    hook_source_hash: str
    model_hash: str
    route_hash: str
    response_manifest_hash: str
    pair_gate_manifest_hash: str
    probability_rows: tuple[tuple[float, ...], ...]
    suffix_jvp_a: tuple[SuffixJVPCertificate, torch.Tensor, torch.Tensor, torch.Tensor]
    suffix_jvp_b: tuple[SuffixJVPCertificate, torch.Tensor, torch.Tensor, torch.Tensor]
    hook: tuple[SuffixJVPCertificate, torch.Tensor, torch.Tensor, torch.Tensor]
    gn_selection: GaussNewtonPairSelectionCertificate
    routes: tuple[ModuleRouteIdentity, ...]
    folds: dict[str, tuple[FoldLogitResponse, ...]]
    manifest: Any
    additive_pair: tuple[str, str]
    gnpir_pair: tuple[str, str]


def _finite_difference_from_certificate(tangent: torch.Tensor, epsilon: float) -> torch.Tensor:
    params = default_toy_suffix_parameters()
    suffix_fn = lambda hidden: toy_suffix_forward(params, hidden)
    return (suffix_fn(_hidden() + epsilon * tangent) - suffix_fn(_hidden() - epsilon * tangent)) / (2.0 * epsilon)


def _additive_control_selection(gn_certificate: GaussNewtonPairSelectionCertificate) -> tuple[tuple[str, str], float]:
    eligible = []
    for pair in gn_certificate.pair_universe:
        if not pair.first_order_eligible:
            continue
        fold_scores = [fold.first_order_delta + fold.lhs_self_energy + fold.rhs_self_energy for fold in pair.fold_scores]
        mean_score = sum(fold_scores) / len(fold_scores)
        eligible.append((mean_score, pair.pair_modules))
    if not eligible:
        raise ValueError("additive control has no eligible pair")
    score, pair_modules = min(eligible, key=lambda item: (item[0], item[1]))
    return pair_modules, score


def build_expected_receipt() -> ExpectedReceipt:
    source_hashes = expected_source_hashes()
    source_manifest_hash = canonical_hash(source_hashes)
    source_hash = manifest_hash_from_parts({"binding": SOURCE_BINDING_LABEL, "claim": CLAIM_BOUNDARY, "source_manifest_hash": source_manifest_hash})
    hook_source_hash = manifest_hash_from_parts(
        {"binding": SOURCE_BINDING_LABEL, "hook": "residual_stream_tangent_injection", "source_manifest_hash": source_manifest_hash}
    )
    params = default_toy_suffix_parameters()
    model_hash = toy_model_hash(params)
    suffix_fn = lambda hidden: toy_suffix_forward(params, hidden)
    logits_a, response_a, cert_a = build_suffix_jvp_certificate(suffix_fn, primal_hidden=_hidden(), tangent=_tangent(1.0), source_hash=source_hash, model_hash=model_hash)
    logits_b, response_b, cert_b = build_suffix_jvp_certificate(suffix_fn, primal_hidden=_hidden(), tangent=-_tangent(1.0), source_hash=source_hash, model_hash=model_hash)
    hook_logits, hook_response, hook_cert = build_suffix_jvp_certificate(
        suffix_fn,
        primal_hidden=_hidden(),
        tangent=_hook_tangent(),
        source_hash=hook_source_hash,
        model_hash=model_hash,
    )
    if tensor_sha256(logits_a) != tensor_sha256(logits_b):
        raise ValueError("rebuilt opposite tangents have different primal logits")
    probability_rows = tensors_to_probability_rows(logits_a)
    routes = _routes()
    manifest = build_pair_gate_manifest(module_order=MODULES, eligible_pairs=_all_pairs(), source_manifest_hash=_sha("suffix-first-order-gate"))
    zero_rows = tuple(tuple(0.0 for _ in row) for row in probability_rows)
    response_rows = {name: zero_rows for name in MODULES}
    response_rows["m0"] = tensor_to_rows(response_a)
    response_rows["m1"] = tensor_to_rows(response_b)
    terminal = {name: -0.02 for name in MODULES}
    terminal.update({"m0": -0.02005, "m1": -0.02005})
    folds = _folds_from_responses(routes, probability_rows=probability_rows, response_rows_by_module=response_rows, terminal_by_module=terminal)
    route_hash = route_identity_universe_hash(routes)
    response_manifest_hash = fold_response_manifest_hash(folds)
    gn_selection = build_gauss_newton_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_responses=folds,
        pair_gate_manifest=manifest,
        expected_route_identity_universe_hash=route_hash,
        expected_fold_response_manifest_hash=response_manifest_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=manifest.manifest_hash,
    )
    additive_pair, _score = _additive_control_selection(gn_selection)
    if gn_selection.selected_pair is None:
        raise ValueError("expected GNPIR selection is empty")
    return ExpectedReceipt(
        source_hashes=source_hashes,
        source_manifest_hash=source_manifest_hash,
        source_hash=source_hash,
        hook_source_hash=hook_source_hash,
        model_hash=model_hash,
        route_hash=route_hash,
        response_manifest_hash=response_manifest_hash,
        pair_gate_manifest_hash=manifest.manifest_hash,
        probability_rows=probability_rows,
        suffix_jvp_a=(cert_a, logits_a, response_a, _finite_difference_from_certificate(_tangent(1.0), cert_a.finite_difference_epsilon)),
        suffix_jvp_b=(cert_b, logits_b, response_b, _finite_difference_from_certificate(-_tangent(1.0), cert_b.finite_difference_epsilon)),
        hook=(hook_cert, hook_logits, hook_response, _finite_difference_from_certificate(_hook_tangent(), hook_cert.finite_difference_epsilon)),
        gn_selection=gn_selection,
        routes=routes,
        folds=folds,
        manifest=manifest,
        additive_pair=additive_pair,
        gnpir_pair=gn_selection.selected_pair.pair_modules,
    )


def _validate_suffix_payload(payload: Mapping[str, Any], expected: tuple[SuffixJVPCertificate, torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
    receipt = SuffixJVPCertificate(**dict(payload))
    cert, logits, response, finite_difference = expected
    validate_suffix_jvp_certificate(
        receipt,
        expected_source_hash=cert.source_hash,
        expected_model_hash=cert.model_hash,
        expected_primal_hash=cert.primal_hash,
        expected_tangent_hash=cert.tangent_hash,
        expected_logits_hash=tensor_sha256(logits),
        expected_response_hash=tensor_sha256(response),
        expected_finite_difference_hash=tensor_sha256(finite_difference),
    )
    # Every deterministic field must equal the independently rebuilt value.
    # wall_seconds and certificate_hash legitimately differ across rebuilds;
    # the former is validated for finiteness by the core validator and the
    # latter is already checked as the receipt's own fixpoint.
    observed_payload = dataclasses.asdict(receipt)
    expected_payload = dataclasses.asdict(cert)
    for key in observed_payload:
        if key in {"wall_seconds", "certificate_hash"}:
            continue
        if observed_payload[key] != expected_payload[key]:
            raise ValueError(f"suffix certificate deterministic field mismatch: {key}")


def validate_gate_b_result(result: Mapping[str, Any]) -> None:
    expected = build_expected_receipt()
    if result.get("runner") != EXPECTED_RUNNER:
        raise ValueError("runner identity mismatch")
    if "self_hash" not in result:
        raise ValueError("missing result self_hash")
    unsigned = dict(result)
    actual_self_hash = unsigned["self_hash"]
    unsigned["self_hash"] = ""
    if actual_self_hash != canonical_hash(unsigned):
        raise ValueError("result self_hash mismatch")
    if result.get("source_hashes") != expected.source_hashes:
        raise ValueError("source hashes mismatch")
    if result.get("source_manifest_hash") != expected.source_manifest_hash:
        raise ValueError("source manifest hash mismatch")
    body = result.get("result")
    if not isinstance(body, Mapping):
        raise ValueError("result body must be an object")
    if body.get("claim_boundary") != CLAIM_BOUNDARY or body.get("gate_scope") != EXPECTED_GATE_SCOPE:
        raise ValueError("claim or scope mismatch")
    costs = body.get("costs")
    expected_costs = {
        "gpu_calls": 0,
        "checkpoint_bytes": 0,
        "pretrained_model_calls": 0,
        "materialization_calls": 0,
        "suffix_jvp_calls": 6,
        "suffix_forward_calls": 6,
        "suffix_function_invocations": 12,
    }
    if not isinstance(costs, Mapping):
        raise ValueError("costs must be an object")
    for key, value in expected_costs.items():
        if costs.get(key) != value:
            raise ValueError(f"cost {key} mismatch")
    expected_memory_bytes = sum(
        item[0].memory_bytes_approx
        for item in (expected.suffix_jvp_a, expected.suffix_jvp_b, expected.hook)
    )
    if costs.get("memory_bytes_approx") != expected_memory_bytes:
        raise ValueError("memory byte accounting mismatch")
    hashes = body.get("hashes")
    expected_hashes = {
        "source_hash": expected.source_hash,
        "hook_source_hash": expected.hook_source_hash,
        "model_hash": expected.model_hash,
        "source_manifest_hash": expected.source_manifest_hash,
        "route_identity_universe_hash": expected.route_hash,
        "fold_response_manifest_hash": expected.response_manifest_hash,
        "pair_gate_manifest_hash": expected.pair_gate_manifest_hash,
    }
    if hashes != expected_hashes:
        raise ValueError("receipt source/model/manifest hashes mismatch")
    if tuple(tuple(float(value) for value in row) for row in body.get("probability_rows", ())) != expected.probability_rows:
        raise ValueError("probability rows mismatch")
    certificates = body.get("certificates")
    if not isinstance(certificates, Mapping):
        raise ValueError("certificates must be an object")
    _validate_suffix_payload(certificates["suffix_jvp_a"], expected.suffix_jvp_a)
    _validate_suffix_payload(certificates["suffix_jvp_b"], expected.suffix_jvp_b)
    _validate_suffix_payload(certificates["hook_scalar_injection"], expected.hook)
    receipt_gn = _gn_selection_from_dict(certificates["gn_pair_selection"])
    validate_gauss_newton_pair_selection(
        receipt_gn,
        module_order=MODULES,
        routes=expected.routes,
        fold_responses=expected.folds,
        pair_gate_manifest=expected.manifest,
        expected_route_identity_universe_hash=expected.route_hash,
        expected_fold_response_manifest_hash=expected.response_manifest_hash,
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
        expected_pair_gate_manifest_hash=expected.pair_gate_manifest_hash,
    )
    if receipt_gn != expected.gn_selection:
        raise ValueError("GN pair selection certificate differs from rebuilt certificate")
    if tuple(body.get("additive_control_selected_pair", ())) != ("m2", "m3"):
        raise ValueError("additive control selection mismatch")
    if tuple(body.get("gnpir_selected_pair", ())) != ("m0", "m1"):
        raise ValueError("GNPIR selection mismatch")
    if expected.additive_pair != ("m2", "m3") or expected.gnpir_pair != ("m0", "m1"):
        raise ValueError("rebuilt selection did not show additive-to-GNPIR change")
    if body.get("selection_changed_by_cross_term") is not True:
        raise ValueError("selection-change flag mismatch")
    expected_pair = expected.gn_selection.selected_pair
    if expected_pair is None:
        raise ValueError("rebuilt GNPIR selection is unexpectedly empty")
    expected_m0_m1 = next(
        pair for pair in expected.gn_selection.pair_universe if pair.pair_modules == ("m0", "m1")
    )
    scalar_checks = {
        "additive_control_selected_score": _additive_control_selection(expected.gn_selection)[1],
        "gn_pair_m0_m1_mean_surrogate": expected_m0_m1.mean_gn_surrogate,
        "gn_pair_m0_m1_cross_bilinear_fold0": expected_m0_m1.fold_scores[0].cross_bilinear,
    }
    for key, expected_value in scalar_checks.items():
        observed = body.get(key)
        if not isinstance(observed, (int, float)) or isinstance(observed, bool) or not math.isclose(
            float(observed), expected_value, rel_tol=0.0, abs_tol=0.0
        ):
            raise ValueError(f"{key} mismatch")


def validate_gate_b_result_file(path: str | Path) -> None:
    payload = json.loads(Path(path).read_text())
    validate_gate_b_result(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a PCQR-V13 suffix-JVP Gate-B result.json receipt.")
    parser.add_argument("result_json", type=Path)
    args = parser.parse_args()
    validate_gate_b_result_file(args.result_json)
    print(json.dumps({"status": "pass", "result_json": str(args.result_json)}, sort_keys=True))


if __name__ == "__main__":
    main()
