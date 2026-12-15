#!/usr/bin/env python3
"""Frozen global route plans for AIR-PCQR V11.

The plan commits to the complete module route universe, not only the selected
prefix.  It therefore separates deterministic construction-time selection
from later hard materialization and held-out evaluation.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from research_propagation.pareto_code_proximal_refinement import SliceState
from research_propagation.pcqr_v11_module_router import (
    ROUTER_VERSION,
    BicardinalityRouteCertificate,
    route_certificate_hash,
    select_top_m_routes,
    validate_route_certificate,
    validate_route_selection_contract,
)


PLAN_VERSION = "air_pcqr_v11_global_route_plan_v1"
TRANSACTION_CONTRACT_VERSION = "air_pcqr_v11_atomic_global_transaction_v1"
SELECTION_POLICY = (
    "eligible:routable_and_negative_surrogate_delta;"
    "optional_gate:projected_reconstruction_and_terminal_nonpositive;"
    "sort:surrogate_delta,module_name,source_current_hash,certificate_hash;"
    "take:top_m_prefix"
)


@dataclasses.dataclass(frozen=True)
class SelectedRouteRecord:
    rank: int
    module_name: str
    route_certificate_hash: str
    source_current_hash: str
    anchor_spec_hash: str
    surrogate_objective_delta_hex: str
    selected_code_events: int
    selected_scale_events: int


@dataclasses.dataclass(frozen=True)
class GlobalRoutePlan:
    plan_version: str
    router_version: str
    transaction_contract_version: str
    selection_policy: str
    planner_source_sha256: str
    router_source_sha256: str
    source_manifest_hash: str
    model_identity_hash: str
    construction_identity_hash: str
    routing_protocol_hash: str
    module_order: tuple[str, ...]
    trusted_route_certificate_hashes: tuple[tuple[str, str], ...]
    route_identity_manifest_hash: str
    route_universe: tuple[BicardinalityRouteCertificate, ...]
    route_universe_hash: str
    top_m: int
    require_projected_common_descent: bool
    eligible_modules: tuple[str, ...]
    selected_routes: tuple[SelectedRouteRecord, ...]
    selected_route_hash: str
    selected_surrogate_delta_sum_hex: str
    selected_code_events: int
    selected_scale_events: int
    hard_materialization_budget: int
    full_model_replay_budget: int
    candidate_checkpoint_bytes: int
    plan_hash: str


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_sha256(name: str, value: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a canonical SHA-256")


def global_route_plan_hash(plan: GlobalRoutePlan) -> str:
    payload = dataclasses.asdict(plan)
    payload.pop("plan_hash")
    return _canonical_hash(payload)


def _selected_record(rank: int, route: BicardinalityRouteCertificate) -> SelectedRouteRecord:
    return SelectedRouteRecord(
        rank=rank,
        module_name=route.module_name,
        route_certificate_hash=route.certificate_hash,
        source_current_hash=route.source_current_hash,
        anchor_spec_hash=route.anchor_spec_hash,
        surrogate_objective_delta_hex=route.surrogate_objective_delta.hex(),
        selected_code_events=len(route.selected_code_indices),
        selected_scale_events=len(route.selected_scale_group_indices),
    )


def build_global_route_plan(
    routes: Sequence[BicardinalityRouteCertificate],
    *,
    route_states: Mapping[str, SliceState],
    expected_route_certificate_hashes: Mapping[str, str],
    module_order: Sequence[str],
    top_m: int,
    require_projected_common_descent: bool,
    source_manifest_hash: str,
    model_identity_hash: str,
    construction_identity_hash: str,
    routing_protocol_hash: str,
) -> GlobalRoutePlan:
    """Freeze a deterministic top-M prefix and its complete input universe."""

    for name, value in {
        "source_manifest_hash": source_manifest_hash,
        "model_identity_hash": model_identity_hash,
        "construction_identity_hash": construction_identity_hash,
        "routing_protocol_hash": routing_protocol_hash,
    }.items():
        _require_sha256(name, value)
    if top_m < 0:
        raise ValueError("top_m must be non-negative")
    if not routes:
        raise ValueError("route universe must be non-empty")

    frozen_order = tuple(module_order)
    if not frozen_order or any(not name for name in frozen_order):
        raise ValueError("module order must contain non-empty names")
    if len(set(frozen_order)) != len(frozen_order):
        raise ValueError("module order must be unique")
    by_name = {route.module_name: route for route in routes}
    if len(by_name) != len(routes):
        raise ValueError("route module names must be unique")
    if set(by_name) != set(frozen_order):
        raise ValueError("module order must exactly cover the route universe")
    if set(route_states) != set(frozen_order):
        raise ValueError("route states must exactly cover the frozen module universe")
    if set(expected_route_certificate_hashes) != set(frozen_order):
        raise ValueError("trusted route certificate hashes must exactly cover the frozen module universe")
    trusted_hashes = tuple((name, expected_route_certificate_hashes[name]) for name in frozen_order)
    for name, value in trusted_hashes:
        _require_sha256(f"expected_route_certificate_hashes[{name}]", value)

    ordered_routes = tuple(by_name[name] for name in frozen_order)
    for route in ordered_routes:
        if route.router_version != ROUTER_VERSION:
            raise ValueError(f"route certificate version mismatch: {route.module_name}")
        if route.certificate_hash != route_certificate_hash(route):
            raise ValueError(f"route certificate hash mismatch: {route.module_name}")
        if route.certificate_hash != expected_route_certificate_hashes[route.module_name]:
            raise ValueError(f"route certificate disagrees with trusted routing-stage manifest: {route.module_name}")
        validate_route_selection_contract(route)
        validate_route_certificate(route_states[route.module_name], route)

    eligible = select_top_m_routes(
        ordered_routes,
        top_m=len(ordered_routes),
        require_projected_common_descent=require_projected_common_descent,
    )
    selected = eligible[:top_m]
    selected_records = tuple(_selected_record(rank, route) for rank, route in enumerate(selected))
    route_universe_hash = _canonical_hash(tuple(dataclasses.asdict(route) for route in ordered_routes))
    selected_route_hash = _canonical_hash(tuple(dataclasses.asdict(record) for record in selected_records))

    planner_path = Path(__file__).resolve()
    router_path = planner_path.with_name("pcqr_v11_module_router.py")
    unsigned = GlobalRoutePlan(
        plan_version=PLAN_VERSION,
        router_version=ROUTER_VERSION,
        transaction_contract_version=TRANSACTION_CONTRACT_VERSION,
        selection_policy=SELECTION_POLICY,
        planner_source_sha256=_file_sha256(planner_path),
        router_source_sha256=_file_sha256(router_path),
        source_manifest_hash=source_manifest_hash,
        model_identity_hash=model_identity_hash,
        construction_identity_hash=construction_identity_hash,
        routing_protocol_hash=routing_protocol_hash,
        module_order=frozen_order,
        trusted_route_certificate_hashes=trusted_hashes,
        route_identity_manifest_hash=_canonical_hash(trusted_hashes),
        route_universe=ordered_routes,
        route_universe_hash=route_universe_hash,
        top_m=top_m,
        require_projected_common_descent=require_projected_common_descent,
        eligible_modules=tuple(route.module_name for route in eligible),
        selected_routes=selected_records,
        selected_route_hash=selected_route_hash,
        selected_surrogate_delta_sum_hex=math.fsum(route.surrogate_objective_delta for route in selected).hex(),
        selected_code_events=sum(len(route.selected_code_indices) for route in selected),
        selected_scale_events=sum(len(route.selected_scale_group_indices) for route in selected),
        hard_materialization_budget=len(selected),
        full_model_replay_budget=int(bool(selected)),
        candidate_checkpoint_bytes=0,
        plan_hash="",
    )
    return dataclasses.replace(unsigned, plan_hash=global_route_plan_hash(unsigned))


def validate_global_route_plan(
    plan: GlobalRoutePlan,
    routes: Sequence[BicardinalityRouteCertificate],
    *,
    route_states: Mapping[str, SliceState],
    expected_route_certificate_hashes: Mapping[str, str],
    module_order: Sequence[str],
    top_m: int,
    require_projected_common_descent: bool,
    source_manifest_hash: str,
    model_identity_hash: str,
    construction_identity_hash: str,
    routing_protocol_hash: str,
) -> None:
    """Rebuild a plan from independently supplied frozen inputs and compare it."""

    if plan.plan_hash != global_route_plan_hash(plan):
        raise ValueError("global route plan hash mismatch")
    expected = build_global_route_plan(
        routes,
        route_states=route_states,
        expected_route_certificate_hashes=expected_route_certificate_hashes,
        module_order=module_order,
        top_m=top_m,
        require_projected_common_descent=require_projected_common_descent,
        source_manifest_hash=source_manifest_hash,
        model_identity_hash=model_identity_hash,
        construction_identity_hash=construction_identity_hash,
        routing_protocol_hash=routing_protocol_hash,
    )
    if plan != expected:
        raise ValueError("global route plan disagrees with frozen inputs or deterministic selection")
