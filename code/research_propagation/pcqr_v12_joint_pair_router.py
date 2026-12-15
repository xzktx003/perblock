#!/usr/bin/env python3
"""PCQR-V12 JFAR CPU Gate-A joint fold-feasibility router.

JFAR is Joint Fold-Feasibility Analytic Routing.  It is a deterministic CPU
certificate over audited fold-wise directional dot products for already-frozen
V11 sparse route certificates.  It is not a Hessian method, not a covariance
model, and not evidence of true pair interaction; it only certifies that a pair
of pre-existing analytic directions jointly satisfies the supplied fold
feasibility dot products under a frozen FP64 summation error bound.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence

from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    route_certificate_hash,
    validate_route_selection_contract,
)


PAIR_ROUTER_VERSION = "pcqr_v12_jfar_joint_fold_feasibility_router_gate_a_v2"
DELTA_BUILDER_CONTRACT = "pcqr_v12_jfar_fold_delta_builder_higham_fp64_v1"
DELTA_BUILDER_SOURCE_SHA256 = hashlib.sha256(DELTA_BUILDER_CONTRACT.encode("utf-8")).hexdigest()
TOP_M = 2
MODULE_COUNT = 7
FOLD_INDICES = (0, 1, 2)
FP64_UNIT_ROUNDOFF = 2.0**-53


@dataclasses.dataclass(frozen=True)
class FoldDirectionalDelta:
    module_name: str
    fold_index: int
    construction_identity_hash: str
    fold_identity_hash: str
    delta_builder_source_sha256: str
    route_certificate_hash: str
    projected_qparam_step_hash: str
    routing_statistics_hash: str
    sparse_support_hash: str
    reconstruction_products: tuple[float, ...]
    terminal_products: tuple[float, ...]
    reconstruction_delta: float
    terminal_delta: float
    reconstruction_abs_product_sum: float
    terminal_abs_product_sum: float
    reconstruction_tolerance: float
    terminal_tolerance: float

    def __post_init__(self) -> None:
        if not self.module_name:
            raise ValueError("fold delta module_name must be non-empty")
        if self.fold_index not in FOLD_INDICES:
            raise ValueError("fold_index must be one of the frozen folds 0, 1, 2")
        for name in (
            "construction_identity_hash",
            "fold_identity_hash",
            "delta_builder_source_sha256",
            "route_certificate_hash",
            "projected_qparam_step_hash",
            "sparse_support_hash",
        ):
            _require_sha256(name, str(getattr(self, name)))
        if self.routing_statistics_hash != "none":
            _require_sha256("routing_statistics_hash", self.routing_statistics_hash)
        if self.delta_builder_source_sha256 != DELTA_BUILDER_SOURCE_SHA256:
            raise ValueError("fold delta builder source hash mismatch")
        _validate_product_tuple("reconstruction_products", self.reconstruction_products)
        _validate_product_tuple("terminal_products", self.terminal_products)
        _assert_derived_delta_fields(
            products=self.reconstruction_products,
            claimed_delta=self.reconstruction_delta,
            claimed_abs_sum=self.reconstruction_abs_product_sum,
            claimed_tolerance=self.reconstruction_tolerance,
            label="reconstruction",
        )
        _assert_derived_delta_fields(
            products=self.terminal_products,
            claimed_delta=self.terminal_delta,
            claimed_abs_sum=self.terminal_abs_product_sum,
            claimed_tolerance=self.terminal_tolerance,
            label="terminal",
        )


@dataclasses.dataclass(frozen=True)
class JointFoldDelta:
    fold_index: int
    reconstruction_delta: float
    terminal_delta: float
    reconstruction_tolerance: float
    terminal_tolerance: float
    reconstruction_margin: float
    terminal_margin: float
    normalized_margin: float


@dataclasses.dataclass(frozen=True)
class JointPairCertificate:
    pair_router_version: str
    pair_modules: tuple[str, str]
    route_certificate_hashes: tuple[str, str]
    projected_qparam_step_hashes: tuple[str, str]
    sparse_support_hashes: tuple[str, str]
    aggregate_surrogate_delta_sum: float
    aggregate_surrogate_delta_sum_hex: str
    worst_fold_normalized_margin: float
    joint_fold_deltas: tuple[JointFoldDelta, ...]
    eligible: bool
    reject_reason: str | None
    empirical_diagnostic: dict[str, float] | None
    candidate_checkpoint_bytes: int
    materialization_calls: int
    pair_hash: str


@dataclasses.dataclass(frozen=True)
class JointPairSelectionCertificate:
    pair_router_version: str
    router_claim_boundary: str
    module_order: tuple[str, ...]
    top_m: int
    construction_identity_hash: str
    fold_identity_hashes: tuple[str, str, str]
    delta_builder_source_sha256: str
    route_universe_hash: str
    directional_delta_manifest_hash: str
    pair_universe_hash: str
    pair_universe: tuple[JointPairCertificate, ...]
    status: str
    failure: str | None
    selected_pair: JointPairCertificate | None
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


def _validate_product_tuple(name: str, products: tuple[float, ...]) -> None:
    if not products:
        raise ValueError(f"{name} must contain at least one support-coordinate product")
    if any(not math.isfinite(float(value)) for value in products):
        raise ValueError(f"{name} must contain only finite floats")


def higham_gamma(count: int) -> float:
    if count <= 0:
        raise ValueError("Higham gamma count must be positive")
    value = count * FP64_UNIT_ROUNDOFF
    if value >= 1.0:
        raise ValueError("Higham gamma undefined for n*u >= 1")
    return value / (1.0 - value)


def higham_fp64_tolerance(products: Sequence[float]) -> tuple[float, float, float]:
    tuple_products = tuple(float(value) for value in products)
    _validate_product_tuple("products", tuple_products)
    delta = math.fsum(tuple_products)
    abs_sum = math.fsum(abs(value) for value in tuple_products)
    tolerance = higham_gamma(len(tuple_products)) * abs_sum
    tolerance = math.nextafter(tolerance, math.inf)
    return delta, abs_sum, tolerance


def sparse_support_hash(route: BicardinalityRouteCertificate) -> str:
    return _canonical_hash(
        {
            "module_name": route.module_name,
            "route_certificate_hash": route.certificate_hash,
            "projected_qparam_step_hash": route.projected_qparam_step_hash,
            "selected_code_indices": route.selected_code_indices,
            "selected_code_directions": route.selected_code_directions,
            "selected_scale_group_indices": route.selected_scale_group_indices,
            "selected_scale_log_steps": route.selected_scale_log_steps,
            "selected_scale_storage_values": route.selected_scale_storage_values,
            "selected_scale_storage_dtype": route.selected_scale_storage_dtype,
        }
    )


def build_fold_directional_delta(
    *,
    module_name: str,
    fold_index: int,
    route: BicardinalityRouteCertificate,
    construction_identity_hash: str,
    fold_identity_hash: str,
    reconstruction_products: Sequence[float],
    terminal_products: Sequence[float],
) -> FoldDirectionalDelta:
    reconstruction = tuple(float(value) for value in reconstruction_products)
    terminal = tuple(float(value) for value in terminal_products)
    expected_support = len(route.selected_code_indices) + len(route.selected_scale_group_indices)
    if len(reconstruction) != expected_support or len(terminal) != expected_support:
        raise ValueError("product tuple length must equal the route sparse support coordinate count")
    rec_delta, rec_abs_sum, rec_tol = higham_fp64_tolerance(reconstruction)
    term_delta, term_abs_sum, term_tol = higham_fp64_tolerance(terminal)
    return FoldDirectionalDelta(
        module_name=module_name,
        fold_index=fold_index,
        construction_identity_hash=construction_identity_hash,
        fold_identity_hash=fold_identity_hash,
        delta_builder_source_sha256=DELTA_BUILDER_SOURCE_SHA256,
        route_certificate_hash=route.certificate_hash,
        projected_qparam_step_hash=route.projected_qparam_step_hash,
        routing_statistics_hash=route.routing_statistics_hash or "none",
        sparse_support_hash=sparse_support_hash(route),
        reconstruction_products=reconstruction,
        terminal_products=terminal,
        reconstruction_delta=rec_delta,
        terminal_delta=term_delta,
        reconstruction_abs_product_sum=rec_abs_sum,
        terminal_abs_product_sum=term_abs_sum,
        reconstruction_tolerance=rec_tol,
        terminal_tolerance=term_tol,
    )


def _assert_derived_delta_fields(
    *,
    products: tuple[float, ...],
    claimed_delta: float,
    claimed_abs_sum: float,
    claimed_tolerance: float,
    label: str,
) -> None:
    expected_delta, expected_abs_sum, expected_tolerance = higham_fp64_tolerance(products)
    for name, value in (
        (f"{label}_delta", claimed_delta),
        (f"{label}_abs_product_sum", claimed_abs_sum),
        (f"{label}_tolerance", claimed_tolerance),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if float(claimed_delta).hex() != expected_delta.hex():
        raise ValueError(f"{label} delta must equal math.fsum(products)")
    if float(claimed_abs_sum).hex() != expected_abs_sum.hex():
        raise ValueError(f"{label} abs_product_sum mismatch")
    if float(claimed_tolerance).hex() != expected_tolerance.hex():
        raise ValueError(f"{label} tolerance must equal frozen Higham FP64 bound")


def joint_pair_hash(pair: JointPairCertificate) -> str:
    payload = dataclasses.asdict(pair)
    payload.pop("pair_hash")
    return _canonical_hash(payload)


def joint_selection_hash(certificate: JointPairSelectionCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def _normalized_margin(delta: float, tolerance: float) -> float:
    raw = tolerance - delta
    denominator = max(abs(tolerance), abs(delta), 1.0)
    return raw / denominator


def route_universe_hash(routes: Sequence[BicardinalityRouteCertificate]) -> str:
    return _canonical_hash(tuple(dataclasses.asdict(route) for route in routes))


def _directional_manifest_hash(deltas: Mapping[str, Sequence[FoldDirectionalDelta]]) -> str:
    return _canonical_hash(
        tuple((module_name, tuple(dataclasses.asdict(delta) for delta in fold_deltas)) for module_name, fold_deltas in sorted(deltas.items()))
    )


def _validate_inputs(
    *,
    module_order: Sequence[str],
    routes: Sequence[BicardinalityRouteCertificate],
    deltas: Mapping[str, Sequence[FoldDirectionalDelta]],
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, BicardinalityRouteCertificate], dict[str, tuple[FoldDirectionalDelta, ...]]]:
    _require_sha256("expected_construction_identity_hash", expected_construction_identity_hash)
    frozen_fold_hashes = tuple(expected_fold_identity_hashes)
    if len(frozen_fold_hashes) != 3:
        raise ValueError("expected_fold_identity_hashes must contain exactly three fold identities")
    for value in frozen_fold_hashes:
        _require_sha256("fold_identity_hash", value)
    frozen_order = tuple(module_order)
    if len(frozen_order) != MODULE_COUNT or len(set(frozen_order)) != MODULE_COUNT or any(not name for name in frozen_order):
        raise ValueError("module_order must contain exactly seven unique non-empty modules")
    if len(routes) != MODULE_COUNT:
        raise ValueError("route universe must contain exactly seven routes")
    by_name = {route.module_name: route for route in routes}
    if len(by_name) != MODULE_COUNT or set(by_name) != set(frozen_order):
        raise ValueError("routes must exactly cover module_order")
    if set(deltas) != set(frozen_order):
        raise ValueError("directional deltas must exactly cover module_order")
    normalized_deltas: dict[str, tuple[FoldDirectionalDelta, ...]] = {}
    for name in frozen_order:
        route = by_name[name]
        validate_route_selection_contract(route)
        if route.certificate_hash != route_certificate_hash(route):
            raise ValueError(f"stale or tampered route certificate hash: {name}")
        fold_deltas = tuple(deltas[name])
        fold_indices = tuple(delta.fold_index for delta in fold_deltas)
        if fold_indices != FOLD_INDICES:
            raise ValueError("V12 Gate A requires exactly the frozen folds (0, 1, 2)")
        for delta in fold_deltas:
            if delta.module_name != name:
                raise ValueError("fold delta module name does not match its key")
            if delta.construction_identity_hash != expected_construction_identity_hash:
                raise ValueError("fold delta construction identity mismatch")
            if delta.fold_identity_hash != frozen_fold_hashes[delta.fold_index]:
                raise ValueError("fold delta fold identity mismatch")
            if delta.route_certificate_hash != route.certificate_hash:
                raise ValueError("fold delta has stale route certificate hash")
            if delta.projected_qparam_step_hash != route.projected_qparam_step_hash:
                raise ValueError("fold delta has stale projected step hash")
            if delta.routing_statistics_hash != (route.routing_statistics_hash or "none"):
                raise ValueError("fold delta routing statistics hash mismatch")
            if delta.sparse_support_hash != sparse_support_hash(route):
                raise ValueError("fold delta sparse support hash mismatch")
            expected_support = len(route.selected_code_indices) + len(route.selected_scale_group_indices)
            if len(delta.reconstruction_products) != expected_support or len(delta.terminal_products) != expected_support:
                raise ValueError("fold delta product length must equal route sparse support coordinate count")
        normalized_deltas[name] = fold_deltas
    return frozen_order, by_name, normalized_deltas


def _pair_certificate(
    lhs: str,
    rhs: str,
    *,
    routes: Mapping[str, BicardinalityRouteCertificate],
    deltas: Mapping[str, tuple[FoldDirectionalDelta, ...]],
) -> JointPairCertificate:
    lhs_route = routes[lhs]
    rhs_route = routes[rhs]
    joint_folds: list[JointFoldDelta] = []
    eligible = True
    reject_reason: str | None = None
    for lhs_delta, rhs_delta in zip(deltas[lhs], deltas[rhs], strict=True):
        reconstruction_delta, _reconstruction_abs_sum, reconstruction_tolerance = higham_fp64_tolerance(
            lhs_delta.reconstruction_products + rhs_delta.reconstruction_products
        )
        terminal_delta, _terminal_abs_sum, terminal_tolerance = higham_fp64_tolerance(
            lhs_delta.terminal_products + rhs_delta.terminal_products
        )
        reconstruction_margin = reconstruction_tolerance - reconstruction_delta
        terminal_margin = terminal_tolerance - terminal_delta
        normalized_margin = min(
            _normalized_margin(reconstruction_delta, reconstruction_tolerance),
            _normalized_margin(terminal_delta, terminal_tolerance),
        )
        if reconstruction_delta > reconstruction_tolerance or terminal_delta > terminal_tolerance:
            eligible = False
            reject_reason = "joint_fold_delta_exceeds_higham_bound"
        joint_folds.append(
            JointFoldDelta(
                fold_index=lhs_delta.fold_index,
                reconstruction_delta=reconstruction_delta,
                terminal_delta=terminal_delta,
                reconstruction_tolerance=reconstruction_tolerance,
                terminal_tolerance=terminal_tolerance,
                reconstruction_margin=reconstruction_margin,
                terminal_margin=terminal_margin,
                normalized_margin=normalized_margin,
            )
        )
    if not lhs_route.routable or not rhs_route.routable:
        eligible = False
        reject_reason = "non_routable_member"
    aggregate = math.fsum((lhs_route.surrogate_objective_delta, rhs_route.surrogate_objective_delta))
    worst_margin = min(fold.normalized_margin for fold in joint_folds)
    unsigned = JointPairCertificate(
        pair_router_version=PAIR_ROUTER_VERSION,
        pair_modules=(lhs, rhs),
        route_certificate_hashes=(lhs_route.certificate_hash, rhs_route.certificate_hash),
        projected_qparam_step_hashes=(lhs_route.projected_qparam_step_hash, rhs_route.projected_qparam_step_hash),
        sparse_support_hashes=(sparse_support_hash(lhs_route), sparse_support_hash(rhs_route)),
        aggregate_surrogate_delta_sum=aggregate,
        aggregate_surrogate_delta_sum_hex=aggregate.hex(),
        worst_fold_normalized_margin=worst_margin,
        joint_fold_deltas=tuple(joint_folds),
        eligible=eligible,
        reject_reason=None if eligible else reject_reason,
        empirical_diagnostic=None,
        candidate_checkpoint_bytes=0,
        materialization_calls=0,
        pair_hash="",
    )
    return dataclasses.replace(unsigned, pair_hash=joint_pair_hash(unsigned))


def build_joint_pair_selection(
    *,
    module_order: Sequence[str],
    routes: Sequence[BicardinalityRouteCertificate],
    fold_deltas: Mapping[str, Sequence[FoldDirectionalDelta]],
    expected_route_universe_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    top_m: int = TOP_M,
) -> JointPairSelectionCertificate:
    if top_m != TOP_M:
        raise ValueError("PCQR-V12 Gate A fixes top_m to 2")
    _require_sha256("expected_route_universe_hash", expected_route_universe_hash)
    frozen_order, by_name, normalized_deltas = _validate_inputs(
        module_order=module_order,
        routes=routes,
        deltas=fold_deltas,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
    )
    actual_route_universe_hash = route_universe_hash(tuple(by_name[name] for name in frozen_order))
    if actual_route_universe_hash != expected_route_universe_hash:
        raise ValueError("route universe does not match the externally frozen hash")
    pairs: list[JointPairCertificate] = []
    for left_index, lhs in enumerate(frozen_order):
        for rhs in frozen_order[left_index + 1 :]:
            pairs.append(_pair_certificate(lhs, rhs, routes=by_name, deltas=normalized_deltas))
    if len(pairs) != 21:
        raise ValueError("joint pair universe must contain exactly 21 pairs")
    eligible = [pair for pair in pairs if pair.eligible]
    selected = (
        min(
            eligible,
            key=lambda pair: (
                pair.aggregate_surrogate_delta_sum,
                -pair.worst_fold_normalized_margin,
                pair.pair_modules,
                pair.pair_hash,
            ),
        )
        if eligible
        else None
    )
    pair_universe_hash = _canonical_hash(tuple(dataclasses.asdict(pair) for pair in pairs))
    unsigned = JointPairSelectionCertificate(
        pair_router_version=PAIR_ROUTER_VERSION,
        router_claim_boundary="fold_feasibility_only_not_hessian_not_true_interaction",
        module_order=frozen_order,
        top_m=top_m,
        construction_identity_hash=expected_construction_identity_hash,
        fold_identity_hashes=tuple(expected_fold_identity_hashes),  # type: ignore[arg-type]
        delta_builder_source_sha256=DELTA_BUILDER_SOURCE_SHA256,
        route_universe_hash=actual_route_universe_hash,
        directional_delta_manifest_hash=_directional_manifest_hash(normalized_deltas),
        pair_universe_hash=pair_universe_hash,
        pair_universe=tuple(pairs),
        status="selected" if selected is not None else "reject",
        failure=None if selected is not None else "no_eligible_pair",
        selected_pair=selected,
        selected_pair_hash=None if selected is None else selected.pair_hash,
        candidate_checkpoint_bytes=0,
        materialization_calls=0,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=joint_selection_hash(unsigned))


def validate_joint_pair_selection(
    certificate: JointPairSelectionCertificate,
    *,
    module_order: Sequence[str],
    routes: Sequence[BicardinalityRouteCertificate],
    fold_deltas: Mapping[str, Sequence[FoldDirectionalDelta]],
    expected_route_universe_hash: str,
    expected_construction_identity_hash: str,
    expected_fold_identity_hashes: Sequence[str],
    top_m: int = TOP_M,
) -> None:
    if certificate.certificate_hash != joint_selection_hash(certificate):
        raise ValueError("joint pair selection certificate hash mismatch")
    if certificate.candidate_checkpoint_bytes != 0 or certificate.materialization_calls != 0:
        raise ValueError("joint pair selection illegally records checkpoint or materialization")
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
        if pair.pair_hash != joint_pair_hash(pair):
            raise ValueError("joint pair certificate hash mismatch")
        if pair.candidate_checkpoint_bytes != 0 or pair.materialization_calls != 0:
            raise ValueError("joint pair certificate illegally records fallback work")
    expected = build_joint_pair_selection(
        module_order=module_order,
        routes=routes,
        fold_deltas=fold_deltas,
        expected_route_universe_hash=expected_route_universe_hash,
        expected_construction_identity_hash=expected_construction_identity_hash,
        expected_fold_identity_hashes=expected_fold_identity_hashes,
        top_m=top_m,
    )
    if certificate != expected:
        raise ValueError("joint pair selection certificate disagrees with frozen inputs")
