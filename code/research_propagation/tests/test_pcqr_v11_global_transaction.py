from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
)
from research_propagation.pcqr_v11_global_plan import build_global_route_plan
from research_propagation.pcqr_v11_global_transaction import (
    HardGateResult,
    global_transaction_receipt_hash,
    materialize_route_certificate,
    run_atomic_global_transaction,
    validate_global_transaction_receipt,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    route_bicardinality_supports,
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


def _route(name: str, state: SliceState) -> BicardinalityRouteCertificate:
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
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.10, 0.05], [0.20, -0.10]]]),
        a=torch.tensor([[2.0, 1.0]]),
        group_size=2,
    )
    return route_bicardinality_supports(
        module_name=name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=RoutingLimits(1, 1.0, 1, 1.0, 1.0, 1.0),
    )


class FakeModules:
    def __init__(self, states: dict[str, SliceState]) -> None:
        self.states = states
        self.live = {name: _clone(state.current) for name, state in states.items()}
        self.apply_calls: list[str] = []
        self.audit_calls: list[str] = []
        self.fail_apply_name: str | None = None
        self.wrong_apply_name: str | None = None

    def snapshot(self, name: str) -> MaterializedSlice:
        return _clone(self.live[name])

    def module_hash(self, name: str) -> str:
        return self.states[name].full_hash(self.live[name])

    def apply(self, name: str, materialized: MaterializedSlice) -> None:
        self.apply_calls.append(name)
        if name == self.fail_apply_name:
            raise RuntimeError("injected apply failure")
        if name == self.wrong_apply_name:
            self.live[name] = _clone(self.states[name].current)
            return
        self.live[name] = _clone(materialized)

    def restore(self, name: str, snapshot: Any) -> None:
        assert isinstance(snapshot, MaterializedSlice)
        self.live[name] = _clone(snapshot)

    def audit(self, name: str, materialized: MaterializedSlice) -> None:
        self.audit_calls.append(name)
        assert self.module_hash(name) == self.states[name].full_hash(materialized)


def _fixture() -> tuple[dict[str, SliceState], list[BicardinalityRouteCertificate], Any, FakeModules]:
    states = {"m0": _state(), "m1": _state()}
    routes = [_route(name, state) for name, state in states.items()]
    plan = build_global_route_plan(
        routes,
        route_states=states,
        expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
        module_order=("m0", "m1"),
        top_m=2,
        require_projected_common_descent=False,
        **IDENTITIES,
    )
    return states, routes, plan, FakeModules(states)


def _run(
    states: dict[str, SliceState],
    routes: list[BicardinalityRouteCertificate],
    plan: Any,
    modules: FakeModules,
    *,
    hard_gate: Any = None,
    replay_end: float = 0.9,
) -> Any:
    gate = hard_gate or (lambda _name, _state, _proposal: HardGateResult(True, "pass"))
    return run_atomic_global_transaction(
        plan=plan,
        routes=routes,
        states=states,
        expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
        module_order=("m0", "m1"),
        top_m=2,
        require_projected_common_descent=False,
        snapshot_module=modules.snapshot,
        module_hash=modules.module_hash,
        apply_materialized=modules.apply,
        restore_module=modules.restore,
        hard_gate=gate,
        global_hard_gate=lambda _materialized: HardGateResult(True, "global_pass"),
        packed_kernel_audit=modules.audit,
        true_terminal_risk=lambda _materialized: replay_end,
        true_terminal_start=1.0,
        terminal_tolerance=0.01,
        **IDENTITIES,
    )


def test_selected_routes_materialize_once_and_commit_after_one_joint_replay() -> None:
    states, routes, plan, modules = _fixture()
    receipt = _run(states, routes, plan, modules)

    assert receipt.status == "global_commit"
    assert receipt.counts.materializations == 2
    assert receipt.counts.global_hard_gates == 1
    assert receipt.counts.applies == 2
    assert receipt.counts.packed_kernel_audits == 2
    assert receipt.counts.full_model_replays == 1
    assert receipt.counts.restores == 0
    assert receipt.restored is False
    assert receipt.receipt_hash == global_transaction_receipt_hash(receipt)
    validate_global_transaction_receipt(plan, receipt)
    assert modules.apply_calls == ["m0", "m1"]
    assert modules.audit_calls == ["m0", "m1"]


def test_joint_replay_rejection_rolls_back_every_selected_module() -> None:
    states, routes, plan, modules = _fixture()
    before = {name: modules.module_hash(name) for name in states}
    receipt = _run(states, routes, plan, modules, replay_end=1.02)

    assert receipt.status == "rollback"
    assert receipt.counts.full_model_replays == 1
    assert receipt.counts.restores == 2
    assert receipt.restored is True
    assert receipt.atomic_rollback_verified is True
    assert {name: modules.module_hash(name) for name in states} == before
    validate_global_transaction_receipt(plan, receipt)


def test_partial_apply_exception_still_rolls_back_all_modules() -> None:
    states, routes, plan, modules = _fixture()
    before = {name: modules.module_hash(name) for name in states}
    modules.fail_apply_name = "m1"
    receipt = _run(states, routes, plan, modules)

    assert receipt.status == "hard_fail"
    assert receipt.counts.applies == 1
    assert receipt.counts.full_model_replays == 0
    assert receipt.counts.restores == 2
    assert receipt.atomic_rollback_verified is True
    assert {name: modules.module_hash(name) for name in states} == before
    validate_global_transaction_receipt(plan, receipt)


def test_wrong_apply_cannot_commit_even_if_callback_returns_normally() -> None:
    states, routes, plan, modules = _fixture()
    modules.wrong_apply_name = "m1"
    receipt = _run(states, routes, plan, modules)

    assert receipt.status == "hard_fail"
    assert receipt.counts.applies == 2
    assert receipt.counts.packed_kernel_audits == 1
    assert receipt.counts.full_model_replays == 0
    assert receipt.restored is True
    validate_global_transaction_receipt(plan, receipt)


def test_local_gate_rejection_performs_no_apply_or_replay() -> None:
    states, routes, plan, modules = _fixture()

    def gate(name: str, _state: SliceState, _proposal: MaterializedSlice) -> HardGateResult:
        return HardGateResult(name != "m1", "pass" if name != "m1" else "injected_reject")

    receipt = _run(states, routes, plan, modules, hard_gate=gate)
    assert receipt.status == "reject"
    assert receipt.counts.materializations == 2
    assert receipt.counts.hard_gates == 2
    assert receipt.counts.applies == 0
    assert receipt.counts.full_model_replays == 0
    assert receipt.restored is True
    validate_global_transaction_receipt(plan, receipt)


def test_global_gate_rejection_performs_no_apply_or_replay() -> None:
    states, routes, plan, modules = _fixture()
    receipt = run_atomic_global_transaction(
        plan=plan,
        routes=routes,
        states=states,
        expected_route_certificate_hashes={route.module_name: route.certificate_hash for route in routes},
        module_order=("m0", "m1"),
        top_m=2,
        require_projected_common_descent=False,
        snapshot_module=modules.snapshot,
        module_hash=modules.module_hash,
        apply_materialized=modules.apply,
        restore_module=modules.restore,
        hard_gate=lambda _name, _state, _proposal: HardGateResult(True, "pass"),
        global_hard_gate=lambda _materialized: HardGateResult(False, "aggregate_terminal_positive"),
        packed_kernel_audit=modules.audit,
        true_terminal_risk=lambda _materialized: 0.9,
        true_terminal_start=1.0,
        terminal_tolerance=0.01,
        **IDENTITIES,
    )
    assert receipt.status == "reject"
    assert receipt.counts.hard_gates == 2
    assert receipt.counts.global_hard_gates == 1
    assert receipt.counts.applies == 0
    assert receipt.counts.full_model_replays == 0
    assert receipt.restored is True
    validate_global_transaction_receipt(plan, receipt)


def test_materializer_detects_rehashed_storage_value_tamper() -> None:
    state = _state()
    route = _route("m0", state)
    assert materialize_route_certificate(state, route)
    bad_values = tuple(value * 1.5 for value in route.selected_scale_storage_values)
    forged = dataclasses.replace(route, selected_scale_storage_values=bad_values, certificate_hash="")
    from research_propagation.pcqr_v11_module_router import route_certificate_hash

    forged = dataclasses.replace(forged, certificate_hash=route_certificate_hash(forged))
    with pytest.raises(ValueError, match="projected qparameter step"):
        materialize_route_certificate(state, forged)


def test_rehashed_receipt_status_or_counts_tamper_is_rejected_semantically() -> None:
    states, routes, plan, modules = _fixture()
    receipt = _run(states, routes, plan, modules)
    forged = dataclasses.replace(receipt, status="rollback", failure="forged", receipt_hash="")
    forged = dataclasses.replace(forged, receipt_hash=global_transaction_receipt_hash(forged))
    with pytest.raises(ValueError, match="contradicts clean global_commit"):
        validate_global_transaction_receipt(plan, forged)

    bad_counts = dataclasses.replace(receipt.counts, full_model_replays=0)
    forged = dataclasses.replace(receipt, counts=bad_counts, receipt_hash="")
    forged = dataclasses.replace(forged, receipt_hash=global_transaction_receipt_hash(forged))
    with pytest.raises(ValueError, match="exactly one"):
        validate_global_transaction_receipt(plan, forged)

    forged = dataclasses.replace(receipt, status="hard_fail", failure="forged failure", receipt_hash="")
    forged = dataclasses.replace(forged, receipt_hash=global_transaction_receipt_hash(forged))
    with pytest.raises(ValueError, match="contradicts clean global_commit"):
        validate_global_transaction_receipt(plan, forged)

    states, routes, plan, modules = _fixture()
    rollback = _run(states, routes, plan, modules, replay_end=1.02)
    forged = dataclasses.replace(rollback, status="hard_fail", failure="forged failure", receipt_hash="")
    forged = dataclasses.replace(forged, receipt_hash=global_transaction_receipt_hash(forged))
    with pytest.raises(ValueError, match="contradicts clean rollback"):
        validate_global_transaction_receipt(plan, forged)

    states, routes, plan, modules = _fixture()

    def rejecting_gate(name: str, _state: SliceState, _proposal: MaterializedSlice) -> HardGateResult:
        return HardGateResult(name != "m1", "pass" if name != "m1" else "reject")

    rejected = _run(states, routes, plan, modules, hard_gate=rejecting_gate)
    forged = dataclasses.replace(rejected, status="hard_fail", failure="forged failure", receipt_hash="")
    forged = dataclasses.replace(forged, receipt_hash=global_transaction_receipt_hash(forged))
    with pytest.raises(ValueError, match="contradicts clean reject"):
        validate_global_transaction_receipt(plan, forged)
