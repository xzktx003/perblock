from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_bicardinality_supports,
    route_certificate_hash,
)
from research_propagation.pcqr_v12_joint_pair_router import (
    DELTA_BUILDER_SOURCE_SHA256,
    PAIR_ROUTER_VERSION,
    TOP_M,
    FoldDirectionalDelta,
    build_fold_directional_delta,
    build_joint_pair_selection,
    higham_fp64_tolerance,
    joint_pair_hash,
    joint_selection_hash,
    route_universe_hash,
    validate_joint_pair_selection,
)


MODULES = ("m0", "m1", "m2", "m3", "m4", "m5", "m6")
CONSTRUCTION_ID = hashlib.sha256(b"construction").hexdigest()
FOLD_IDS = tuple(hashlib.sha256(f"fold-{index}".encode()).hexdigest() for index in range(3))


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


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


def _route(name: str, delta: float) -> BicardinalityRouteCertificate:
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
    route = route_bicardinality_supports(
        module_name=name,
        state=state,
        mgda=mgda,
        metric=_metric(),
        limits=RoutingLimits(1, 1.0, 1, 1.0, 1.0, 1.0),
        reconstruction_qparam_grad=torch.full((6,), -1.0),
        terminal_qparam_grad=torch.full((6,), -1.0),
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


def _routes(deltas: tuple[float, ...] = (-0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1)) -> tuple[BicardinalityRouteCertificate, ...]:
    return tuple(_route(name, delta) for name, delta in zip(MODULES, deltas, strict=True))


def _products(value: float) -> tuple[float, float]:
    half = value / 2.0
    return (half, half)


def _folds(
    routes: tuple[BicardinalityRouteCertificate, ...],
    *,
    value: float = -0.01,
    overrides: dict[tuple[str, int], tuple[float, float]] | None = None,
) -> dict[str, tuple[FoldDirectionalDelta, ...]]:
    overrides = {} if overrides is None else overrides
    out: dict[str, tuple[FoldDirectionalDelta, ...]] = {}
    for route in routes:
        rows = []
        for fold in range(3):
            rec, term = overrides.get((route.module_name, fold), (value, value))
            rows.append(
                build_fold_directional_delta(
                    module_name=route.module_name,
                    fold_index=fold,
                    route=route,
                    construction_identity_hash=CONSTRUCTION_ID,
                    fold_identity_hash=FOLD_IDS[fold],
                    reconstruction_products=_products(rec),
                    terminal_products=_products(term),
                )
            )
        out[route.module_name] = tuple(rows)
    return out


def _build(routes: tuple[BicardinalityRouteCertificate, ...], folds: dict[str, tuple[FoldDirectionalDelta, ...]]):
    return build_joint_pair_selection(
        module_order=MODULES,
        routes=routes,
        fold_deltas=folds,
        expected_route_universe_hash=route_universe_hash(routes),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )


def _validate(cert, routes, folds) -> None:
    validate_joint_pair_selection(
        cert,
        module_order=MODULES,
        routes=routes,
        fold_deltas=folds,
        expected_route_universe_hash=route_universe_hash(routes),
        expected_construction_identity_hash=CONSTRUCTION_ID,
        expected_fold_identity_hashes=FOLD_IDS,
    )


def test_gate_a_enumerates_twenty_one_pairs_and_no_work_bytes() -> None:
    routes = _routes()
    folds = _folds(routes)
    cert = _build(routes, folds)

    assert cert.pair_router_version == PAIR_ROUTER_VERSION
    assert cert.router_claim_boundary == "fold_feasibility_only_not_hessian_not_true_interaction"
    assert len(cert.pair_universe) == 21
    assert cert.status == "selected"
    assert cert.selected_pair is not None
    assert cert.candidate_checkpoint_bytes == 0
    assert cert.materialization_calls == 0
    assert all(pair.candidate_checkpoint_bytes == 0 and pair.materialization_calls == 0 for pair in cert.pair_universe)
    _validate(cert, routes, folds)

    with pytest.raises(ValueError, match="externally frozen hash"):
        build_joint_pair_selection(
            module_order=MODULES,
            routes=routes,
            fold_deltas=folds,
            expected_route_universe_hash=_sha("other-route-universe"),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
        )


def test_builder_recomputes_delta_abs_sum_and_higham_tolerance() -> None:
    routes = _routes()
    delta = _folds(routes)["m0"][0]
    expected_delta, expected_abs, expected_tol = higham_fp64_tolerance(delta.reconstruction_products)
    assert delta.reconstruction_delta.hex() == expected_delta.hex()
    assert delta.reconstruction_abs_product_sum.hex() == expected_abs.hex()
    assert delta.reconstruction_tolerance.hex() == expected_tol.hex()
    assert delta.delta_builder_source_sha256 == DELTA_BUILDER_SOURCE_SHA256


def test_zero_interaction_common_descent_matches_v11_top2() -> None:
    routes = _routes()
    cert = _build(routes, _folds(routes))
    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m1")


def test_best_independent_pair_joint_conflict_changes_selection() -> None:
    routes = _routes()
    overrides = {
        ("m0", 1): (0.1, 0.1),
        ("m1", 1): (0.1, 0.1),
    }
    cert = _build(routes, _folds(routes, value=-0.2, overrides=overrides))

    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m2")
    rejected = next(pair for pair in cert.pair_universe if pair.pair_modules == ("m0", "m1"))
    assert rejected.eligible is False
    assert rejected.reject_reason == "joint_fold_delta_exceeds_higham_bound"


def test_large_positive_delta_cannot_pass_by_inflated_tolerance_attack() -> None:
    routes = _routes()
    delta = _folds(routes, value=10.0)["m0"][0]
    with pytest.raises(ValueError, match="Higham FP64"):
        dataclasses.replace(delta, reconstruction_tolerance=1e9)


def test_all_rejected_fails_closed() -> None:
    routes = _routes()
    cert = _build(routes, _folds(routes, value=0.01))
    assert cert.status == "reject"
    assert cert.failure == "no_eligible_pair"
    assert cert.selected_pair is None


def test_tie_break_uses_modules_then_hash_after_margin_direction() -> None:
    routes = _routes((-0.5, -0.5, -0.5, -0.1, -0.1, -0.1, -0.1))
    cert = _build(routes, _folds(routes))

    assert cert.selected_pair is not None
    assert cert.selected_pair.pair_modules == ("m0", "m1")


def test_identity_stale_hash_fold_mismatch_nan_and_order_errors_rejected() -> None:
    routes = _routes()
    folds = _folds(routes)
    first = folds["m0"][0]

    bad = dict(folds)
    bad["m0"] = (dataclasses.replace(first, route_certificate_hash=_sha("stale")), *bad["m0"][1:])
    with pytest.raises(ValueError, match="stale route"):
        _build(routes, bad)

    bad = dict(folds)
    bad["m0"] = bad["m0"][:2]
    with pytest.raises(ValueError, match="frozen folds"):
        _build(routes, bad)

    bad = dict(folds)
    bad["m0"] = (dataclasses.replace(first, construction_identity_hash=_sha("other")), *bad["m0"][1:])
    with pytest.raises(ValueError, match="construction identity"):
        _build(routes, bad)

    with pytest.raises(ValueError, match="finite"):
        build_fold_directional_delta(
            module_name="m0",
            fold_index=0,
            route=routes[0],
            construction_identity_hash=CONSTRUCTION_ID,
            fold_identity_hash=FOLD_IDS[0],
            reconstruction_products=(float("nan"), 0.0),
            terminal_products=(0.0, 0.0),
        )

    with pytest.raises(ValueError, match="exactly seven"):
        build_joint_pair_selection(
            module_order=MODULES[:6],
            routes=routes[:6],
            fold_deltas={key: folds[key] for key in MODULES[:6]},
            expected_route_universe_hash=route_universe_hash(routes[:6]),
            expected_construction_identity_hash=CONSTRUCTION_ID,
            expected_fold_identity_hashes=FOLD_IDS,
        )


def test_tamper_pair_certificate_selection_certificate_and_illegal_fallback_rejected() -> None:
    routes = _routes()
    folds = _folds(routes)
    cert = _build(routes, folds)
    assert cert.selected_pair is not None

    bad_pair = dataclasses.replace(cert.pair_universe[0], eligible=not cert.pair_universe[0].eligible)
    bad_universe = (bad_pair, *cert.pair_universe[1:])
    forged = dataclasses.replace(cert, pair_universe=bad_universe, certificate_hash=joint_selection_hash(dataclasses.replace(cert, pair_universe=bad_universe, certificate_hash="")))
    with pytest.raises(ValueError, match="pair certificate hash"):
        _validate(forged, routes, folds)

    fallback = dataclasses.replace(cert, materialization_calls=1, certificate_hash="")
    fallback = dataclasses.replace(fallback, certificate_hash=joint_selection_hash(fallback))
    with pytest.raises(ValueError, match="checkpoint or materialization"):
        _validate(fallback, routes, folds)

    forged = dataclasses.replace(cert, status="selected" if cert.status == "reject" else "reject", certificate_hash="")
    forged = dataclasses.replace(forged, certificate_hash=joint_selection_hash(forged))
    with pytest.raises(ValueError, match="disagrees"):
        _validate(forged, routes, folds)


def test_non_symmetric_pairs_and_serialization_hash_fixpoint() -> None:
    routes = _routes()
    cert = _build(routes, _folds(routes))
    names = [pair.pair_modules for pair in cert.pair_universe]
    assert len(names) == len(set(names)) == 21
    assert not any((rhs, lhs) in set(names) for lhs, rhs in names)
    assert all(pair.pair_hash == joint_pair_hash(pair) for pair in cert.pair_universe)
    assert cert.certificate_hash == joint_selection_hash(cert)
    encoded = json.dumps(dataclasses.asdict(cert), sort_keys=True, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["certificate_hash"] == cert.certificate_hash
