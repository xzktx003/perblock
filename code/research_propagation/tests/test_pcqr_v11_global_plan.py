from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
)
from research_propagation.pcqr_v11_global_plan import (
    GlobalRoutePlan,
    build_global_route_plan,
    global_route_plan_hash,
    validate_global_route_plan,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_bicardinality_supports,
    route_certificate_hash,
)


def _identity(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


IDENTITIES = {
    "source_manifest_hash": _identity("sources"),
    "model_identity_hash": _identity("model"),
    "construction_identity_hash": _identity("construction"),
    "routing_protocol_hash": _identity("protocol"),
}


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state() -> SliceState:
    anchor = AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
        scales=torch.ones((1, 2)),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone(current))


def _metric() -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.10, 0.05], [0.20, -0.10]]]),
        a=torch.tensor([[2.0, 1.0]]),
        group_size=2,
    )


def _route(name: str, delta: float, *, with_linear_deltas: bool = False) -> BicardinalityRouteCertificate:
    state = _state()
    direction = torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])
    mgda = MGDAResult(
        accepted=True,
        reason="test_common_descent",
        lambd=0.5,
        direction=direction,
        combined_gradient=-direction,
        g_r_dot_d=-1.0,
        g_t_dot_d=-1.0,
        denominator=1.0,
        kkt_stationarity=0.0,
        kkt_checked=True,
        common_descent=True,
    )
    gradient = torch.full((6,), -1.0) if with_linear_deltas else None
    route = route_bicardinality_supports(
        module_name=name,
        state=state,
        mgda=mgda,
        metric=_metric(),
        limits=RoutingLimits(1, 1.0, 1, 1.0, 1.0, 1.0),
        reconstruction_qparam_grad=gradient,
        terminal_qparam_grad=gradient,
    )
    zero = route.zero_objective
    changed = dataclasses.replace(
        route,
        surrogate_trial_objective=zero + delta,
        surrogate_objective_delta=delta,
        selected_increment_delta=delta,
        routable=delta < 0,
        reject_reason=None if delta < 0 else "surrogate_objective_not_improved",
        certificate_hash="",
    )
    return dataclasses.replace(changed, certificate_hash=route_certificate_hash(changed))


def _plan(
    routes: list[BicardinalityRouteCertificate],
    *,
    order: tuple[str, ...],
    top_m: int = 2,
    require_common: bool = False,
) -> GlobalRoutePlan:
    states = {name: _state() for name in order}
    expected_hashes = {route.module_name: route.certificate_hash for route in routes}
    return build_global_route_plan(
        routes,
        route_states=states,
        expected_route_certificate_hashes=expected_hashes,
        module_order=order,
        top_m=top_m,
        require_projected_common_descent=require_common,
        **IDENTITIES,
    )


def test_plan_freezes_complete_universe_and_is_input_order_invariant() -> None:
    routes = [_route("m2", -0.2), _route("m0", -0.3), _route("m1", 0.0)]
    order = ("m0", "m1", "m2")
    first = _plan(routes, order=order, top_m=1)
    second = _plan(list(reversed(routes)), order=order, top_m=1)

    assert first == second
    assert tuple(route.module_name for route in first.route_universe) == order
    assert first.eligible_modules == ("m0", "m2")
    assert tuple(record.module_name for record in first.selected_routes) == ("m0",)
    assert first.selected_routes[0].surrogate_objective_delta_hex == (-0.3).hex()
    assert first.hard_materialization_budget == 1
    assert first.full_model_replay_budget == 1
    assert first.candidate_checkpoint_bytes == 0
    assert first.plan_hash == global_route_plan_hash(first)


def test_plan_validator_rejects_rehashed_selection_tamper() -> None:
    routes = [_route("m0", -0.3), _route("m1", -0.2)]
    order = ("m0", "m1")
    plan = _plan(routes, order=order, top_m=1)
    forged = dataclasses.replace(plan, selected_routes=(), plan_hash="")
    forged = dataclasses.replace(forged, plan_hash=global_route_plan_hash(forged))

    with pytest.raises(ValueError, match="disagrees"):
        validate_global_route_plan(
            forged,
            routes,
            route_states={name: _state() for name in order},
            expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
            module_order=order,
            top_m=1,
            require_projected_common_descent=False,
            **IDENTITIES,
        )


def test_plan_validator_rejects_route_universe_replacement() -> None:
    routes = [_route("m0", -0.3), _route("m1", -0.2)]
    order = ("m0", "m1")
    plan = _plan(routes, order=order)
    replaced = [_route("m0", -0.3), _route("m1", -0.4)]

    with pytest.raises(ValueError, match="disagrees"):
        validate_global_route_plan(
            plan,
            replaced,
            route_states={name: _state() for name in order},
            expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
            module_order=order,
            top_m=2,
            require_projected_common_descent=False,
            **IDENTITIES,
        )


def test_common_descent_gate_and_tie_break_are_frozen() -> None:
    alpha = _route("a", -0.2, with_linear_deltas=True)
    zeta = _route("z", -0.2, with_linear_deltas=True)
    bad = _route("bad", -0.5, with_linear_deltas=True)
    bad = dataclasses.replace(bad, projected_reconstruction_linear_delta=0.1, certificate_hash="")
    bad = dataclasses.replace(bad, certificate_hash=route_certificate_hash(bad))

    plan = _plan([zeta, bad, alpha], order=("a", "bad", "z"), top_m=2, require_common=True)
    assert plan.eligible_modules == ("a", "z")
    assert tuple(record.module_name for record in plan.selected_routes) == ("a", "z")


def test_plan_rejects_dummy_universe_bad_identity_and_incomplete_order() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        _plan([], order=())
    route = _route("m0", -0.1)
    with pytest.raises(ValueError, match="canonical SHA-256"):
        build_global_route_plan(
            [route],
            route_states={"m0": _state()},
            expected_route_certificate_hashes={"m0": route.certificate_hash},
            module_order=("m0",),
            top_m=1,
            require_projected_common_descent=False,
            **{**IDENTITIES, "model_identity_hash": "not-a-hash"},
        )
    with pytest.raises(ValueError, match="exactly cover"):
        _plan([route], order=("m0", "m1"))


def test_rehashed_route_source_identity_is_rejected_against_frozen_state() -> None:
    route = _route("m0", -0.1)
    forged = dataclasses.replace(route, source_current_hash="1" * 64, certificate_hash="")
    forged = dataclasses.replace(forged, certificate_hash=route_certificate_hash(forged))

    with pytest.raises(ValueError, match="source current"):
        build_global_route_plan(
            [forged],
            route_states={"m0": _state()},
            expected_route_certificate_hashes={"m0": forged.certificate_hash},
            module_order=("m0",),
            top_m=1,
            require_projected_common_descent=False,
            **IDENTITIES,
        )


def test_rehashed_objective_is_rejected_against_routing_stage_manifest() -> None:
    route = _route("m0", -0.1)
    forged = dataclasses.replace(
        route,
        surrogate_trial_objective=route.zero_objective - 999.0,
        surrogate_objective_delta=-999.0,
        selected_increment_delta=-999.0,
        routable=True,
        reject_reason=None,
        certificate_hash="",
    )
    forged = dataclasses.replace(forged, certificate_hash=route_certificate_hash(forged))

    with pytest.raises(ValueError, match="trusted routing-stage manifest"):
        build_global_route_plan(
            [forged],
            route_states={"m0": _state()},
            expected_route_certificate_hashes={"m0": route.certificate_hash},
            module_order=("m0",),
            top_m=1,
            require_projected_common_descent=False,
            **IDENTITIES,
        )
