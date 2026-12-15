#!/usr/bin/env python3
"""PCQR-V13 GNPIR CPU Gate-A Gauss-Newton pair router.

GNPIR is Gauss-Newton Pair Interaction Routing over frozen logits.  It is a
pure CPU algebraic certificate that scores already-frozen sparse module routes
under a first-order eligible-pair gate.  The quadratic term is the cross-entropy
logit Gauss-Newton bilinear form

    B_t(u, v) = sum_i p_ti u_ti v_ti - (sum_i p_ti u_ti)(sum_i p_ti v_ti)

evaluated independently for each token, then frozen-mean reduced across the
token block.  The claim is deliberately narrow: this is a frozen-logit
linearization certificate, not a true parameter Hessian, not a held-out
guarantee, and not a checkpoint or materialization procedure.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence


PAIR_ROUTER_VERSION = "pcqr_v13_gnpir_gauss_newton_pair_router_gate_a_v1"
RESPONSE_BUILDER_CONTRACT = "pcqr_v13_gnpir_fold_response_builder_contract_v1"
RESPONSE_BUILDER_SOURCE_SHA256 = hashlib.sha256(RESPONSE_BUILDER_CONTRACT.encode("utf-8")).hexdigest()
PAIR_GATE_MANIFEST_VERSION = "pcqr_v13_first_order_pair_gate_manifest_v1"
TOP_M = 2
MODULE_COUNT = 7
FOLD_INDICES = (0, 1, 2)
PROBABILITY_SUM_ABS_TOL = 1e-12
PSD_ABS_TOL = 1e-12
FP64_UNIT_ROUNDOFF = 2.0**-53


@dataclasses.dataclass(frozen=True)
class ModuleRouteIdentity:
    module_name: str
    route_certificate_hash: str
    projected_step_hash: str

    def __post_init__(self) -> None:
        if not self.module_name:
            raise ValueError("route identity module_name must be non-empty")
        _require_sha256("route_certificate_hash", self.route_certificate_hash)
        _require_sha256("projected_step_hash", self.projected_step_hash)


@dataclasses.dataclass(frozen=True)
class FoldLogitResponse:
    module_name: str
    fold_index: int
    construction_identity_hash: str
    fold_identity_hash: str
    route_certificate_hash: str
    projected_step_hash: str
    response_builder_source_sha256: str
    probability_rows: tuple[tuple[float, ...], ...]
    response_rows: tuple[tuple[float, ...], ...]
    probability_hash: str
    response_hash: str
    reconstruction_first_order_delta: float
    terminal_first_order_delta: float
    first_order_delta: float
    self_bilinear: float
    self_energy: float
    certificate_hash: str

    def __post_init__(self) -> None:
        if not self.module_name:
            raise ValueError("fold response module_name must be non-empty")
        if self.fold_index not in FOLD_INDICES:
            raise ValueError("fold_index must be one of the frozen folds 0, 1, 2")
        for name in (
            "construction_identity_hash",
            "fold_identity_hash",
            "route_certificate_hash",
            "projected_step_hash",
            "response_builder_source_sha256",
            "probability_hash",
            "response_hash",
        ):
            _require_sha256(name, str(getattr(self, name)))
        if self.response_builder_source_sha256 != RESPONSE_BUILDER_SOURCE_SHA256:
            raise ValueError("fold response builder source hash mismatch")
        _validate_probability_rows(self.probability_rows)
        _validate_response_rows(self.response_rows, probability_rows=self.probability_rows)
        if self.probability_hash != probability_hash(self.probability_rows):
            raise ValueError("fold response probability hash mismatch")
        if self.response_hash != response_hash(self.response_rows):
            raise ValueError("fold response rows hash mismatch")
        first_order = float(self.terminal_first_order_delta)
        self_bilinear = ce_logit_hessian_bilinear(self.probability_rows, self.response_rows, self.response_rows)
        self_energy = 0.5 * self_bilinear
        if self_bilinear < -PSD_ABS_TOL:
            raise ValueError("cross-entropy logit Gauss-Newton self bilinear must be PSD within tolerance")
        _require_finite("reconstruction_first_order_delta", self.reconstruction_first_order_delta)
        _require_finite("terminal_first_order_delta", self.terminal_first_order_delta)
        _require_exact_float("first_order_delta", self.first_order_delta, first_order)
        _require_exact_float("self_bilinear", self.self_bilinear, self_bilinear)
        _require_exact_float("self_energy", self.self_energy, self_energy)
        if self.certificate_hash and self.certificate_hash != fold_response_hash(self):
            raise ValueError("fold response certificate hash mismatch")


@dataclasses.dataclass(frozen=True)
class PairGateManifest:
    manifest_version: str
    module_order: tuple[str, ...]
    eligible_pairs: tuple[tuple[str, str], ...]
    source_manifest_hash: str
    manifest_hash: str

    def __post_init__(self) -> None:
        if self.manifest_version != PAIR_GATE_MANIFEST_VERSION:
            raise ValueError("unexpected pair gate manifest version")
        _validate_module_order(self.module_order)
        _require_sha256("source_manifest_hash", self.source_manifest_hash)
        _validate_pair_list(self.eligible_pairs, self.module_order)
        if self.manifest_hash and self.manifest_hash != pair_gate_manifest_hash(self):
            raise ValueError("pair gate manifest hash mismatch")


@dataclasses.dataclass(frozen=True)
class FoldGaussNewtonPairScore:
    fold_index: int
    first_order_delta: float
    lhs_self_energy: float
    rhs_self_energy: float
    cross_bilinear: float
    pair_surrogate: float
    combined_quadratic_surrogate: float
    decomposition_abs_error: float
    decomposition_tolerance: float


@dataclasses.dataclass(frozen=True)
class GaussNewtonPairCertificate:
    pair_router_version: str
    pair_modules: tuple[str, str]
    route_certificate_hashes: tuple[str, str]
    projected_step_hashes: tuple[str, str]
    first_order_eligible: bool
    gn_eligible: bool
    reject_reason: str | None
    fold_scores: tuple[FoldGaussNewtonPairScore, ...]
    mean_gn_surrogate: float
    mean_gn_surrogate_hex: str
    worst_fold_surrogate: float
    candidate_checkpoint_bytes: int
    materialization_calls: int
    pair_hash: str


@dataclasses.dataclass(frozen=True)
class GaussNewtonPairSelectionCertificate:
    pair_router_version: str
    router_claim_boundary: str
    module_order: tuple[str, ...]
    top_m: int
    construction_identity_hash: str
    fold_identity_hashes: tuple[str, str, str]
    response_builder_source_sha256: str
    route_identity_universe_hash: str
    fold_response_manifest_hash: str
    first_order_pair_gate_manifest_hash: str
    pair_universe_hash: str
    pair_universe: tuple[GaussNewtonPairCertificate, ...]
    status: str
    failure: str | None
    selected_pair: GaussNewtonPairCertificate | None
    selected_pair_hash: str | None
    candidate_checkpoint_bytes: int
    materialization_calls: int
    certificate_hash: str


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a canonical SHA-256")


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")


def _require_exact_float(name: str, actual: float, expected: float) -> None:
    _require_finite(name, actual)
    if float(actual).hex() != float(expected).hex():
        raise ValueError(f"{name} must equal the deterministic FP64 recomputation")


def _validate_module_order(module_order: Sequence[str]) -> tuple[str, ...]:
    frozen = tuple(module_order)
    if len(frozen) != MODULE_COUNT or len(set(frozen)) != MODULE_COUNT or any(not name for name in frozen):
        raise ValueError("module_order must contain exactly seven unique non-empty modules")
    return frozen


def _validate_pair_list(pairs: Sequence[tuple[str, str]], module_order: Sequence[str]) -> tuple[tuple[str, str], ...]:
    frozen_order = tuple(module_order)
    allowed_modules = set(frozen_order)
    order_index = {name: index for index, name in enumerate(frozen_order)}
    normalized = tuple((str(lhs), str(rhs)) for lhs, rhs in pairs)
    if len(set(normalized)) != len(normalized):
        raise ValueError("eligible pair manifest contains duplicate pairs")
    for lhs, rhs in normalized:
        if lhs not in allowed_modules or rhs not in allowed_modules or lhs == rhs:
            raise ValueError("eligible pair manifest contains an invalid pair")
        if order_index[lhs] >= order_index[rhs]:
            raise ValueError("eligible pair manifest must use module_order canonical pair orientation")
    return normalized


def _validate_probability_row(probability_row: Sequence[float]) -> tuple[float, ...]:
    probability = tuple(float(value) for value in probability_row)
    if not probability:
        raise ValueError("probability row must be non-empty")
    if any(not math.isfinite(value) or value < 0.0 for value in probability):
        raise ValueError("probability row must contain finite non-negative floats")
    total = math.fsum(probability)
    if abs(total - 1.0) > PROBABILITY_SUM_ABS_TOL:
        raise ValueError("each probability row sum must equal 1 within frozen strict tolerance")
    return probability


def _validate_probability_rows(probability_rows: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    rows = tuple(_validate_probability_row(row) for row in probability_rows)
    if not rows:
        raise ValueError("probability_rows must contain at least one token row")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("probability_rows must have a fixed vocabulary width")
    return rows


def _validate_response_row(response_row: Sequence[float], *, expected_length: int) -> tuple[float, ...]:
    response = tuple(float(value) for value in response_row)
    if len(response) != expected_length:
        raise ValueError("response row shape must match probability row")
    if any(not math.isfinite(value) for value in response):
        raise ValueError("response row must contain only finite floats")
    return response


def _validate_response_rows(
    response_rows: Sequence[Sequence[float]],
    *,
    probability_rows: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    probabilities = _validate_probability_rows(probability_rows)
    if len(response_rows) != len(probabilities):
        raise ValueError("response_rows token count must match probability_rows")
    rows = tuple(_validate_response_row(row, expected_length=len(probabilities[index])) for index, row in enumerate(response_rows))
    return rows


def probability_hash(probability_rows: Sequence[Sequence[float]]) -> str:
    probability = _validate_probability_rows(probability_rows)
    return _canonical_hash({"probability_rows": probability})


def response_hash(response_rows: Sequence[Sequence[float]]) -> str:
    rows = tuple(tuple(float(value) for value in row) for row in response_rows)
    if not rows or any(not row or any(not math.isfinite(value) for value in row) for row in rows):
        raise ValueError("response_rows must be non-empty and finite")
    return _canonical_hash({"response_rows": rows})


def route_identity_universe_hash(routes: Sequence[ModuleRouteIdentity]) -> str:
    return _canonical_hash(tuple(dataclasses.asdict(route) for route in routes))


def fold_response_hash(response: FoldLogitResponse) -> str:
    payload = dataclasses.asdict(response)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def pair_gate_manifest_hash(manifest: PairGateManifest) -> str:
    payload = dataclasses.asdict(manifest)
    payload.pop("manifest_hash")
    return _canonical_hash(payload)


def gauss_newton_pair_hash(pair: GaussNewtonPairCertificate) -> str:
    payload = dataclasses.asdict(pair)
    payload.pop("pair_hash")
    return _canonical_hash(payload)


def gauss_newton_selection_hash(certificate: GaussNewtonPairSelectionCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def build_pair_gate_manifest(
    *,
    module_order: Sequence[str],
    eligible_pairs: Sequence[tuple[str, str]],
    source_manifest_hash: str,
) -> PairGateManifest:
    frozen_order = _validate_module_order(module_order)
    normalized = _validate_pair_list(eligible_pairs, frozen_order)
    unsigned = PairGateManifest(
        manifest_version=PAIR_GATE_MANIFEST_VERSION,
        module_order=frozen_order,
        eligible_pairs=normalized,
        source_manifest_hash=source_manifest_hash,
        manifest_hash="",
    )
    return dataclasses.replace(unsigned, manifest_hash=pair_gate_manifest_hash(unsigned))


def build_fold_logit_response(
    *,
    module_name: str,
    fold_index: int,
    route: ModuleRouteIdentity,
    construction_identity_hash: str,
    fold_identity_hash: str,
    probability_rows: Sequence[Sequence[float]],
    response_rows: Sequence[Sequence[float]],
    reconstruction_first_order_delta: float,
    terminal_first_order_delta: float,
) -> FoldLogitResponse:
    if module_name != route.module_name:
        raise ValueError("response module_name must match route identity")
    probability = _validate_probability_rows(probability_rows)
    response = _validate_response_rows(response_rows, probability_rows=probability)
    first_order = float(terminal_first_order_delta)
    self_bilinear = ce_logit_hessian_bilinear(probability, response, response)
    if self_bilinear < -PSD_ABS_TOL:
        raise ValueError("cross-entropy logit Gauss-Newton self bilinear must be PSD within tolerance")
    self_energy = 0.5 * self_bilinear
    unsigned = FoldLogitResponse(
        module_name=module_name,
        fold_index=fold_index,
        construction_identity_hash=construction_identity_hash,
        fold_identity_hash=fold_identity_hash,
        route_certificate_hash=route.route_certificate_hash,
        projected_step_hash=route.projected_step_hash,
        response_builder_source_sha256=RESPONSE_BUILDER_SOURCE_SHA256,
        probability_rows=probability,
        response_rows=response,
        probability_hash=probability_hash(probability),
        response_hash=response_hash(response),
        reconstruction_first_order_delta=float(reconstruction_first_order_delta),
        terminal_first_order_delta=float(terminal_first_order_delta),
        first_order_delta=first_order,
        self_bilinear=self_bilinear,
        self_energy=self_energy,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=fold_response_hash(unsigned))


def ce_logit_hessian_bilinear(
    probability_rows: Sequence[Sequence[float]],
    lhs_response_rows: Sequence[Sequence[float]],
    rhs_response_rows: Sequence[Sequence[float]],
) -> float:
    probabilities = _validate_probability_rows(probability_rows)
    lhs_rows = _validate_response_rows(lhs_response_rows, probability_rows=probabilities)
    rhs_rows = _validate_response_rows(rhs_response_rows, probability_rows=probabilities)
    token_values = tuple(
        _ce_logit_hessian_bilinear_row(probability, lhs, rhs)
        for probability, lhs, rhs in zip(probabilities, lhs_rows, rhs_rows, strict=True)
    )
    return math.fsum(token_values) / len(token_values)


def _ce_logit_hessian_bilinear_row(probability: Sequence[float], lhs: Sequence[float], rhs: Sequence[float]) -> float:
    weighted_product = math.fsum(prob * left * right for prob, left, right in zip(probability, lhs, rhs, strict=True))
    lhs_mean = math.fsum(prob * left for prob, left in zip(probability, lhs, strict=True))
    rhs_mean = math.fsum(prob * right for prob, right in zip(probability, rhs, strict=True))
    return math.fsum((weighted_product, -lhs_mean * rhs_mean))


def _decomposition_tolerance(*values: float) -> float:
    scale = max(*(abs(value) for value in values), 1.0)
    return math.nextafter(128.0 * FP64_UNIT_ROUNDOFF * scale, math.inf)


def fold_response_manifest_hash(responses: Mapping[str, Sequence[FoldLogitResponse]]) -> str:
    return _canonical_hash(
        tuple((module_name, tuple(dataclasses.asdict(response) for response in fold_responses)) for module_name, fold_responses in sorted(responses.items()))
    )


def _validate_inputs(
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    pair_gate_manifest: PairGateManifest,
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    expected_pair_gate_manifest_hash: str,
) -> tuple[tuple[str, ...], dict[str, ModuleRouteIdentity], dict[str, tuple[FoldLogitResponse, ...]], tuple[str, str, str]]:
    frozen_order = _validate_module_order(module_order)
    _require_sha256("expected_route_identity_universe_hash", expected_route_identity_universe_hash)
    _require_sha256("expected_fold_response_manifest_hash", expected_fold_response_manifest_hash)
    _require_sha256("expected_construction_identity_hash", expected_construction_identity_hash)
    _require_sha256("expected_pair_gate_manifest_hash", expected_pair_gate_manifest_hash)
    fold_hashes = tuple(expected_fold_identity_hashes)
    if len(fold_hashes) != 3:
        raise ValueError("expected_fold_identity_hashes must contain exactly three fold identities")
    for fold_hash in fold_hashes:
        _require_sha256("fold_identity_hash", fold_hash)
    if len(routes) != MODULE_COUNT:
        raise ValueError("route identity universe must contain exactly seven routes")
    by_name = {route.module_name: route for route in routes}
    if len(by_name) != MODULE_COUNT or set(by_name) != set(frozen_order):
        raise ValueError("route identities must exactly cover module_order")
    actual_route_hash = route_identity_universe_hash(tuple(by_name[name] for name in frozen_order))
    if actual_route_hash != expected_route_identity_universe_hash:
        raise ValueError("route identity universe hash must match externally frozen hash")
    if pair_gate_manifest.manifest_hash != pair_gate_manifest_hash(pair_gate_manifest):
        raise ValueError("first-order pair gate manifest hash mismatch")
    if pair_gate_manifest.manifest_hash != expected_pair_gate_manifest_hash:
        raise ValueError("first-order pair gate manifest must match externally frozen hash")
    if pair_gate_manifest.module_order != frozen_order:
        raise ValueError("first-order pair gate manifest module_order mismatch")
    _validate_pair_list(pair_gate_manifest.eligible_pairs, frozen_order)
    if set(fold_responses) != set(frozen_order):
        raise ValueError("fold responses must exactly cover module_order")
    normalized: dict[str, tuple[FoldLogitResponse, ...]] = {}
    for name in frozen_order:
        route = by_name[name]
        rows = tuple(fold_responses[name])
        if tuple(row.fold_index for row in rows) != FOLD_INDICES:
            raise ValueError("V13 Gate A requires exactly the frozen folds (0, 1, 2)")
        for row in rows:
            if row.certificate_hash != fold_response_hash(row):
                raise ValueError("fold response certificate hash mismatch")
            if row.module_name != name:
                raise ValueError("fold response module name does not match its key")
            if row.construction_identity_hash != expected_construction_identity_hash:
                raise ValueError("fold response construction identity mismatch")
            if row.fold_identity_hash != fold_hashes[row.fold_index]:
                raise ValueError("fold response fold identity mismatch")
            if row.route_certificate_hash != route.route_certificate_hash:
                raise ValueError("fold response has stale route certificate hash")
            if row.projected_step_hash != route.projected_step_hash:
                raise ValueError("fold response has stale projected step hash")
        normalized[name] = rows
    if fold_response_manifest_hash(normalized) != expected_fold_response_manifest_hash:
        raise ValueError("fold response manifest must match externally frozen hash")
    return frozen_order, by_name, normalized, (fold_hashes[0], fold_hashes[1], fold_hashes[2])


def _pair_certificate(
    lhs: str,
    rhs: str,
    *,
    routes: Mapping[str, ModuleRouteIdentity],
    fold_responses: Mapping[str, tuple[FoldLogitResponse, ...]],
    eligible_pairs: set[tuple[str, str]],
) -> GaussNewtonPairCertificate:
    lhs_route = routes[lhs]
    rhs_route = routes[rhs]
    first_order_eligible = (lhs, rhs) in eligible_pairs
    gn_eligible = first_order_eligible
    reject_reason = None if first_order_eligible else "first_order_pair_gate_reject"
    fold_scores: list[FoldGaussNewtonPairScore] = []
    for lhs_response, rhs_response in zip(fold_responses[lhs], fold_responses[rhs], strict=True):
        if lhs_response.probability_hash != rhs_response.probability_hash:
            raise ValueError("paired fold responses must share the same probability hash")
        cross = ce_logit_hessian_bilinear(lhs_response.probability_rows, lhs_response.response_rows, rhs_response.response_rows)
        combined_response = tuple(
            tuple(math.fsum((left, right)) for left, right in zip(lhs_row, rhs_row, strict=True))
            for lhs_row, rhs_row in zip(lhs_response.response_rows, rhs_response.response_rows, strict=True)
        )
        combined_quadratic = 0.5 * ce_logit_hessian_bilinear(lhs_response.probability_rows, combined_response, combined_response)
        first_order = math.fsum((lhs_response.first_order_delta, rhs_response.first_order_delta))
        pair_surrogate = math.fsum((first_order, lhs_response.self_energy, rhs_response.self_energy, cross))
        combined_surrogate = math.fsum((first_order, combined_quadratic))
        error = abs(pair_surrogate - combined_surrogate)
        tolerance = _decomposition_tolerance(pair_surrogate, combined_surrogate, first_order, cross, lhs_response.self_energy, rhs_response.self_energy)
        if error > tolerance:
            raise ValueError("Gauss-Newton pair decomposition exceeds deterministic FP64 tolerance")
        if pair_surrogate > tolerance:
            gn_eligible = False
            if first_order_eligible:
                reject_reason = "gn_pair_surrogate_positive"
        fold_scores.append(
            FoldGaussNewtonPairScore(
                fold_index=lhs_response.fold_index,
                first_order_delta=first_order,
                lhs_self_energy=lhs_response.self_energy,
                rhs_self_energy=rhs_response.self_energy,
                cross_bilinear=cross,
                pair_surrogate=pair_surrogate,
                combined_quadratic_surrogate=combined_surrogate,
                decomposition_abs_error=error,
                decomposition_tolerance=tolerance,
            )
        )
    mean_surrogate = math.fsum(score.pair_surrogate for score in fold_scores) / len(fold_scores)
    worst_surrogate = max(score.pair_surrogate for score in fold_scores)
    unsigned = GaussNewtonPairCertificate(
        pair_router_version=PAIR_ROUTER_VERSION,
        pair_modules=(lhs, rhs),
        route_certificate_hashes=(lhs_route.route_certificate_hash, rhs_route.route_certificate_hash),
        projected_step_hashes=(lhs_route.projected_step_hash, rhs_route.projected_step_hash),
        first_order_eligible=first_order_eligible,
        gn_eligible=gn_eligible,
        reject_reason=reject_reason,
        fold_scores=tuple(fold_scores),
        mean_gn_surrogate=mean_surrogate,
        mean_gn_surrogate_hex=mean_surrogate.hex(),
        worst_fold_surrogate=worst_surrogate,
        candidate_checkpoint_bytes=0,
        materialization_calls=0,
        pair_hash="",
    )
    return dataclasses.replace(unsigned, pair_hash=gauss_newton_pair_hash(unsigned))


def build_gauss_newton_pair_selection(
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    pair_gate_manifest: PairGateManifest,
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    expected_pair_gate_manifest_hash: str,
    top_m: int = TOP_M,
) -> GaussNewtonPairSelectionCertificate:
    if top_m != TOP_M:
        raise ValueError("PCQR-V13 Gate A fixes top_m to 2")
    frozen_order, by_name, normalized_responses, fold_hashes = _validate_inputs(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        pair_gate_manifest=pair_gate_manifest,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
        expected_pair_gate_manifest_hash=expected_pair_gate_manifest_hash,
    )
    eligible_pairs = set(pair_gate_manifest.eligible_pairs)
    pairs: list[GaussNewtonPairCertificate] = []
    for left_index, lhs in enumerate(frozen_order):
        for rhs in frozen_order[left_index + 1 :]:
            pairs.append(_pair_certificate(lhs, rhs, routes=by_name, fold_responses=normalized_responses, eligible_pairs=eligible_pairs))
    if len(pairs) != 21:
        raise ValueError("Gauss-Newton pair universe must contain exactly 21 pairs")
    eligible = [pair for pair in pairs if pair.gn_eligible]
    selected = (
        min(
            eligible,
            key=lambda pair: (
                pair.mean_gn_surrogate,
                pair.worst_fold_surrogate,
                pair.pair_modules,
                pair.pair_hash,
            ),
        )
        if eligible
        else None
    )
    pair_universe_hash = _canonical_hash(tuple(dataclasses.asdict(pair) for pair in pairs))
    unsigned = GaussNewtonPairSelectionCertificate(
        pair_router_version=PAIR_ROUTER_VERSION,
        router_claim_boundary="frozen_logit_linearization_gauss_newton_not_parameter_hessian_not_heldout_guarantee",
        module_order=frozen_order,
        top_m=top_m,
        construction_identity_hash=expected_construction_identity_hash,
        fold_identity_hashes=fold_hashes,
        response_builder_source_sha256=RESPONSE_BUILDER_SOURCE_SHA256,
        route_identity_universe_hash=expected_route_identity_universe_hash,
        fold_response_manifest_hash=expected_fold_response_manifest_hash,
        first_order_pair_gate_manifest_hash=expected_pair_gate_manifest_hash,
        pair_universe_hash=pair_universe_hash,
        pair_universe=tuple(pairs),
        status="selected" if selected is not None else "reject",
        failure=None if selected is not None else "no_gn_eligible_pair",
        selected_pair=selected,
        selected_pair_hash=None if selected is None else selected.pair_hash,
        candidate_checkpoint_bytes=0,
        materialization_calls=0,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=gauss_newton_selection_hash(unsigned))


def validate_gauss_newton_pair_selection(
    certificate: GaussNewtonPairSelectionCertificate,
    *,
    module_order: Sequence[str],
    routes: Sequence[ModuleRouteIdentity],
    fold_responses: Mapping[str, Sequence[FoldLogitResponse]],
    pair_gate_manifest: PairGateManifest,
    expected_route_identity_universe_hash: str,
    expected_fold_response_manifest_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    expected_pair_gate_manifest_hash: str,
    top_m: int = TOP_M,
) -> None:
    if certificate.certificate_hash != gauss_newton_selection_hash(certificate):
        raise ValueError("Gauss-Newton pair selection certificate hash mismatch")
    if certificate.candidate_checkpoint_bytes != 0 or certificate.materialization_calls != 0:
        raise ValueError("Gauss-Newton pair selection illegally records checkpoint or materialization")
    names = [pair.pair_modules for pair in certificate.pair_universe]
    if len(names) != 21 or len(set(names)) != 21:
        raise ValueError("pair universe must contain 21 unique pairs")
    name_set = set(names)
    for lhs, rhs in names:
        if lhs == rhs:
            raise ValueError("pair universe contains duplicate-module pair")
        if (rhs, lhs) in name_set:
            raise ValueError("pair universe contains symmetric duplicate pair")
    for pair in certificate.pair_universe:
        if pair.pair_hash != gauss_newton_pair_hash(pair):
            raise ValueError("Gauss-Newton pair certificate hash mismatch")
        if pair.candidate_checkpoint_bytes != 0 or pair.materialization_calls != 0:
            raise ValueError("Gauss-Newton pair certificate illegally records fallback work")
    expected = build_gauss_newton_pair_selection(
        module_order=module_order,
        routes=routes,
        fold_responses=fold_responses,
        pair_gate_manifest=pair_gate_manifest,
        expected_route_identity_universe_hash=expected_route_identity_universe_hash,
        expected_fold_response_manifest_hash=expected_fold_response_manifest_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
        expected_pair_gate_manifest_hash=expected_pair_gate_manifest_hash,
        top_m=top_m,
    )
    if certificate != expected:
        raise ValueError("Gauss-Newton pair selection certificate disagrees with frozen inputs")
