#!/usr/bin/env python3
"""Atomic one-replay transaction core for AIR-PCQR V11."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from research_propagation.pareto_code_proximal_refinement import (
    MaterializedSlice,
    SliceState,
    materialize_w3_slice_from_storage,
    qparam_step_from_current_to_trial,
    tensor_sha256,
)
from research_propagation.pcqr_v11_global_plan import (
    GlobalRoutePlan,
    global_route_plan_hash,
    validate_global_route_plan,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    validate_route_certificate,
)


RECEIPT_VERSION = "air_pcqr_v11_atomic_global_transaction_receipt_v1"


@dataclasses.dataclass(frozen=True)
class HardGateResult:
    passed: bool
    reason: str
    metrics: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        names = tuple(name for name, _ in self.metrics)
        if not self.reason:
            raise ValueError("hard gate reason must be non-empty")
        if names != tuple(sorted(set(names))):
            raise ValueError("hard gate metric names must be unique and sorted")
        if any(not math.isfinite(value) for _, value in self.metrics):
            raise ValueError("hard gate metrics must be finite")


@dataclasses.dataclass(frozen=True)
class TransactionCounts:
    selected_modules: int
    snapshots: int
    materializations: int
    hard_gates: int
    global_hard_gates: int
    applies: int
    packed_kernel_audits: int
    full_model_replays: int
    restores: int


@dataclasses.dataclass(frozen=True)
class GlobalTransactionReceipt:
    receipt_version: str
    status: str
    plan_hash: str
    route_universe_hash: str
    selected_route_hash: str
    selected_modules: tuple[str, ...]
    pre_module_hashes: tuple[tuple[str, str], ...]
    snapshotted_modules: tuple[str, ...]
    materialized_hashes: tuple[tuple[str, str], ...]
    hard_gate_results: tuple[tuple[str, HardGateResult], ...]
    global_hard_gate_result: HardGateResult | None
    applied_modules: tuple[str, ...]
    audited_modules: tuple[str, ...]
    restored_modules: tuple[str, ...]
    post_module_hashes: tuple[tuple[str, str], ...]
    counts: TransactionCounts
    true_terminal_start: float
    true_terminal_end: float | None
    terminal_tolerance: float
    restored: bool
    atomic_rollback_verified: bool
    candidate_checkpoint_bytes: int
    temporary_checkpoint_bytes: int
    failure: str | None
    receipt_hash: str


class _GateRejected(RuntimeError):
    pass


class _ReplayRejected(RuntimeError):
    pass


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def global_transaction_receipt_hash(receipt: GlobalTransactionReceipt) -> str:
    payload = dataclasses.asdict(receipt)
    payload.pop("receipt_hash")
    return _canonical_hash(payload)


def _validate_hash_pairs(name: str, pairs: tuple[tuple[str, str], ...]) -> None:
    names = tuple(module_name for module_name, _ in pairs)
    if len(set(names)) != len(names):
        raise ValueError(f"{name} contains duplicate module names")
    for module_name, value in pairs:
        if not module_name:
            raise ValueError(f"{name} contains an empty module name")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{name} contains a non-canonical SHA-256")


def validate_global_transaction_receipt(
    plan: GlobalRoutePlan,
    receipt: GlobalTransactionReceipt,
) -> None:
    """Validate receipt integrity and all observable transaction invariants."""

    if receipt.receipt_hash != global_transaction_receipt_hash(receipt):
        raise ValueError("global transaction receipt hash mismatch")
    if plan.plan_hash != global_route_plan_hash(plan):
        raise ValueError("global route plan hash mismatch")
    if receipt.receipt_version != RECEIPT_VERSION:
        raise ValueError("global transaction receipt version mismatch")
    if (
        receipt.plan_hash != plan.plan_hash
        or receipt.route_universe_hash != plan.route_universe_hash
        or receipt.selected_route_hash != plan.selected_route_hash
    ):
        raise ValueError("global transaction receipt does not bind the supplied route plan")
    selected = tuple(record.module_name for record in plan.selected_routes)
    if receipt.selected_modules != selected:
        raise ValueError("global transaction selected modules disagree with route plan")
    if receipt.candidate_checkpoint_bytes != 0 or receipt.temporary_checkpoint_bytes != 0:
        raise ValueError("global transaction receipt records forbidden checkpoint bytes")
    if not math.isfinite(receipt.true_terminal_start):
        raise ValueError("global transaction start risk must be finite")
    if receipt.true_terminal_end is not None and not math.isfinite(receipt.true_terminal_end):
        raise ValueError("global transaction end risk must be finite when present")
    if receipt.terminal_tolerance < 0 or not math.isfinite(receipt.terminal_tolerance):
        raise ValueError("global transaction tolerance must be finite and non-negative")

    _validate_hash_pairs("pre_module_hashes", receipt.pre_module_hashes)
    _validate_hash_pairs("materialized_hashes", receipt.materialized_hashes)
    _validate_hash_pairs("post_module_hashes", receipt.post_module_hashes)
    pre_names = tuple(name for name, _ in receipt.pre_module_hashes)
    materialized_names = tuple(name for name, _ in receipt.materialized_hashes)
    gate_names = tuple(name for name, _ in receipt.hard_gate_results)
    post_names = tuple(name for name, _ in receipt.post_module_hashes)
    for sequence_name, names in {
        "pre hashes": pre_names,
        "snapshots": receipt.snapshotted_modules,
        "materializations": materialized_names,
        "hard gates": gate_names,
        "applies": receipt.applied_modules,
        "audits": receipt.audited_modules,
        "restores": receipt.restored_modules,
        "post hashes": post_names,
    }.items():
        if names != selected[: len(names)]:
            raise ValueError(f"global transaction {sequence_name} must be a selected-module prefix")
    if gate_names != materialized_names[: len(gate_names)]:
        raise ValueError("global transaction hard gates do not match materialized modules")
    if receipt.audited_modules != receipt.applied_modules[: len(receipt.audited_modules)]:
        raise ValueError("global transaction audits do not match applied modules")

    counts = receipt.counts
    if counts.selected_modules != len(selected):
        raise ValueError("global transaction selected-module count mismatch")
    expected_counts = {
        "snapshots": len(receipt.snapshotted_modules),
        "materializations": len(receipt.materialized_hashes),
        "hard_gates": len(receipt.hard_gate_results),
        "global_hard_gates": int(receipt.global_hard_gate_result is not None),
        "applies": len(receipt.applied_modules),
        "packed_kernel_audits": len(receipt.audited_modules),
        "restores": len(receipt.restored_modules),
    }
    for count_name, expected in expected_counts.items():
        if getattr(counts, count_name) != expected:
            raise ValueError(f"global transaction {count_name} count mismatch")
    if counts.full_model_replays not in (0, 1) or counts.full_model_replays > plan.full_model_replay_budget:
        raise ValueError("global transaction replay count exceeds plan budget")
    if receipt.global_hard_gate_result is not None and counts.hard_gates != len(selected):
        raise ValueError("global hard gate requires all per-module gates")
    expected_atomic = receipt.status != "global_commit" and receipt.restored
    if receipt.atomic_rollback_verified is not expected_atomic:
        raise ValueError("global transaction atomic rollback flag is inconsistent")
    if receipt.restored is not (receipt.pre_module_hashes == receipt.post_module_hashes):
        raise ValueError("global transaction restored flag disagrees with module hashes")
    all_per_module_gates_pass = all(result.passed for _, result in receipt.hard_gate_results)
    local_gate_reject_trace = bool(
        receipt.hard_gate_results
        and not receipt.hard_gate_results[-1][1].passed
        and all(result.passed for _, result in receipt.hard_gate_results[:-1])
        and receipt.global_hard_gate_result is None
    )
    global_gate_reject_trace = bool(
        gate_names == selected
        and all_per_module_gates_pass
        and receipt.global_hard_gate_result is not None
        and not receipt.global_hard_gate_result.passed
    )
    clean_zero_trace = bool(
        not selected
        and not any(dataclasses.asdict(counts).values())
        and not pre_names
        and not materialized_names
        and not gate_names
        and receipt.global_hard_gate_result is None
        and not post_names
        and receipt.true_terminal_end is None
        and receipt.restored
    )
    clean_commit_trace = bool(
        selected
        and pre_names == selected
        and receipt.snapshotted_modules == selected
        and materialized_names == selected
        and gate_names == selected
        and all_per_module_gates_pass
        and receipt.global_hard_gate_result is not None
        and receipt.global_hard_gate_result.passed
        and receipt.applied_modules == selected
        and receipt.audited_modules == selected
        and counts.full_model_replays == 1
        and receipt.true_terminal_end is not None
        and receipt.true_terminal_end <= receipt.true_terminal_start + receipt.terminal_tolerance
        and receipt.post_module_hashes == receipt.materialized_hashes
        and not receipt.restored
        and not receipt.restored_modules
    )
    clean_rollback_trace = bool(
        selected
        and pre_names == selected
        and receipt.snapshotted_modules == selected
        and materialized_names == selected
        and gate_names == selected
        and all_per_module_gates_pass
        and receipt.global_hard_gate_result is not None
        and receipt.global_hard_gate_result.passed
        and receipt.applied_modules == selected
        and receipt.audited_modules == selected
        and counts.full_model_replays == 1
        and receipt.true_terminal_end is not None
        and receipt.true_terminal_end > receipt.true_terminal_start + receipt.terminal_tolerance
        and receipt.post_module_hashes == receipt.pre_module_hashes
        and receipt.restored_modules == selected
        and receipt.restored
    )
    clean_reject_trace = bool(
        selected
        and pre_names == selected
        and receipt.snapshotted_modules == selected
        and receipt.applied_modules == ()
        and receipt.audited_modules == ()
        and counts.full_model_replays == 0
        and receipt.true_terminal_end is None
        and receipt.post_module_hashes == receipt.pre_module_hashes
        and receipt.restored_modules == selected
        and receipt.restored
        and (local_gate_reject_trace is not global_gate_reject_trace)
    )
    inferred = tuple(
        status
        for status, matches in (
            ("zero", clean_zero_trace),
            ("global_commit", clean_commit_trace),
            ("rollback", clean_rollback_trace),
            ("reject", clean_reject_trace),
        )
        if matches
    )
    if len(inferred) > 1:
        raise ValueError("global transaction trace matches multiple clean terminal states")
    if inferred and receipt.status != inferred[0]:
        raise ValueError(f"global transaction status contradicts clean {inferred[0]} trace")

    if receipt.status == "zero":
        if selected or any(dataclasses.asdict(counts).values()) or receipt.failure is not None:
            raise ValueError("zero receipt must have an empty plan execution and no failure")
        if not receipt.restored or receipt.true_terminal_end is not None:
            raise ValueError("zero receipt postconditions are inconsistent")
    elif receipt.status == "global_commit":
        if not selected or pre_names != selected or post_names != selected:
            raise ValueError("global commit must hash every selected module before and after")
        if receipt.snapshotted_modules != selected:
            raise ValueError("global commit must snapshot every selected module")
        if materialized_names != selected or gate_names != selected:
            raise ValueError("global commit must materialize and gate every selected module")
        if receipt.applied_modules != selected or receipt.audited_modules != selected:
            raise ValueError("global commit must apply and audit every selected module")
        if receipt.post_module_hashes != receipt.materialized_hashes:
            raise ValueError("global commit live module hashes must equal certified materialized hashes")
        if not all_per_module_gates_pass:
            raise ValueError("global commit requires every per-module hard gate to pass")
        if receipt.global_hard_gate_result is None or not receipt.global_hard_gate_result.passed:
            raise ValueError("global commit requires a passing global hard gate")
        if counts.full_model_replays != 1 or receipt.true_terminal_end is None:
            raise ValueError("global commit requires exactly one finite replay")
        if receipt.true_terminal_end > receipt.true_terminal_start + receipt.terminal_tolerance:
            raise ValueError("global commit violates terminal tolerance")
        if receipt.restored or receipt.restored_modules or receipt.failure is not None:
            raise ValueError("global commit cannot be restored or carry a failure")
    elif receipt.status == "rollback":
        if materialized_names != selected or receipt.applied_modules != selected or receipt.audited_modules != selected:
            raise ValueError("rollback must follow a complete joint apply and audit")
        if receipt.snapshotted_modules != selected or gate_names != selected or not all_per_module_gates_pass:
            raise ValueError("rollback requires complete snapshots and passing per-module gates")
        if receipt.global_hard_gate_result is None or not receipt.global_hard_gate_result.passed:
            raise ValueError("rollback requires a passing global hard gate before replay")
        if counts.full_model_replays != 1 or receipt.true_terminal_end is None:
            raise ValueError("rollback requires exactly one finite replay")
        if receipt.true_terminal_end <= receipt.true_terminal_start + receipt.terminal_tolerance:
            raise ValueError("rollback receipt does not violate terminal tolerance")
        if pre_names != selected or post_names != selected or receipt.restored_modules != selected:
            raise ValueError("rollback must restore every selected module")
        if not receipt.restored or receipt.failure is None:
            raise ValueError("rollback restoration/failure metadata is incomplete")
    elif receipt.status == "reject":
        if counts.full_model_replays != 0 or receipt.applied_modules or receipt.audited_modules:
            raise ValueError("hard-gate rejection must precede apply and replay")
        if pre_names != selected or post_names != selected or receipt.restored_modules != selected:
            raise ValueError("hard-gate rejection must restore every selected module")
        if receipt.snapshotted_modules != selected:
            raise ValueError("hard-gate rejection must snapshot every selected module")
        per_module_reject = bool(receipt.hard_gate_results) and not receipt.hard_gate_results[-1][1].passed
        global_reject = receipt.global_hard_gate_result is not None and not receipt.global_hard_gate_result.passed
        if per_module_reject is global_reject:
            raise ValueError("reject receipt must identify exactly one per-module or global gate rejection")
        if per_module_reject and not all(result.passed for _, result in receipt.hard_gate_results[:-1]):
            raise ValueError("per-module rejection must stop at the first failing hard gate")
        if global_reject and not all_per_module_gates_pass:
            raise ValueError("global rejection requires every per-module hard gate to pass")
        if not receipt.restored or receipt.failure is None:
            raise ValueError("reject restoration/failure metadata is incomplete")
    elif receipt.status == "hard_fail":
        if receipt.failure is None:
            raise ValueError("hard-fail receipt must record a failure")
    else:
        raise ValueError("unknown global transaction receipt status")


def materialize_route_certificate(
    state: SliceState,
    route: BicardinalityRouteCertificate,
) -> MaterializedSlice:
    """Materialize one selected sparse route exactly once from stored values."""

    validate_route_certificate(state, route)
    if not route.routable:
        raise ValueError("only a routable certificate may be materialized")
    codes = state.current.codes.detach().clone()
    scales = state.current.scales.detach().clone()
    flat_codes = codes.reshape(-1)
    flat_scales = scales.reshape(-1)
    for index, direction in zip(route.selected_code_indices, route.selected_code_directions, strict=True):
        flat_codes[index] += direction
    for index, storage_value in zip(
        route.selected_scale_group_indices,
        route.selected_scale_storage_values,
        strict=True,
    ):
        flat_scales[index] = torch.tensor(storage_value, dtype=scales.dtype, device=scales.device)
    materialized = materialize_w3_slice_from_storage(state.anchor_spec, codes, scales, state.current.qzeros)
    projected = qparam_step_from_current_to_trial(state.anchor_spec, state.current, materialized)
    if tensor_sha256(projected) != route.projected_qparam_step_hash:
        raise ValueError("materialized route disagrees with certified projected qparameter step")
    return materialized


def _ordered_hashes(
    module_names: Sequence[str],
    module_hash: Callable[[str], str],
) -> tuple[tuple[str, str], ...]:
    pairs = tuple((name, module_hash(name)) for name in module_names)
    for name, value in pairs:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"module hash must be a canonical SHA-256: {name}")
    return pairs


def run_atomic_global_transaction(
    *,
    plan: GlobalRoutePlan,
    routes: Sequence[BicardinalityRouteCertificate],
    states: Mapping[str, SliceState],
    expected_route_certificate_hashes: Mapping[str, str],
    module_order: Sequence[str],
    top_m: int,
    require_projected_common_descent: bool,
    source_manifest_hash: str,
    model_identity_hash: str,
    construction_identity_hash: str,
    routing_protocol_hash: str,
    snapshot_module: Callable[[str], Any],
    module_hash: Callable[[str], str],
    apply_materialized: Callable[[str, MaterializedSlice], None],
    restore_module: Callable[[str, Any], None],
    hard_gate: Callable[[str, SliceState, MaterializedSlice], HardGateResult],
    global_hard_gate: Callable[[Mapping[str, MaterializedSlice]], HardGateResult],
    packed_kernel_audit: Callable[[str, MaterializedSlice], None],
    true_terminal_risk: Callable[[Mapping[str, MaterializedSlice]], float],
    true_terminal_start: float,
    terminal_tolerance: float,
) -> GlobalTransactionReceipt:
    """Apply all selected modules jointly, replay once, then commit or roll back."""

    if not math.isfinite(true_terminal_start):
        raise ValueError("true_terminal_start must be finite")
    if terminal_tolerance < 0 or not math.isfinite(terminal_tolerance):
        raise ValueError("terminal_tolerance must be finite and non-negative")
    validate_global_route_plan(
        plan,
        routes,
        route_states=states,
        expected_route_certificate_hashes=expected_route_certificate_hashes,
        module_order=module_order,
        top_m=top_m,
        require_projected_common_descent=require_projected_common_descent,
        source_manifest_hash=source_manifest_hash,
        model_identity_hash=model_identity_hash,
        construction_identity_hash=construction_identity_hash,
        routing_protocol_hash=routing_protocol_hash,
    )

    route_by_name = {route.module_name: route for route in routes}
    selected_names = tuple(record.module_name for record in plan.selected_routes)
    if set(selected_names) - set(states):
        raise ValueError("selected module state is missing")
    for name in selected_names:
        validate_route_certificate(states[name], route_by_name[name])

    snapshots: dict[str, Any] = {}
    pre_hashes: tuple[tuple[str, str], ...] = ()
    materialized: dict[str, MaterializedSlice] = {}
    materialized_hashes: list[tuple[str, str]] = []
    gate_results: list[tuple[str, HardGateResult]] = []
    global_gate_result: HardGateResult | None = None
    snapshotted_names: list[str] = []
    applied_names: list[str] = []
    audited_names: list[str] = []
    restored_names: list[str] = []
    status = "zero" if not selected_names else "hard_fail"
    failure: str | None = None
    true_terminal_end: float | None = None
    snapshot_count = 0
    materialization_count = 0
    gate_count = 0
    global_gate_count = 0
    apply_count = 0
    audit_count = 0
    replay_count = 0
    restore_count = 0

    try:
        pre_hashes = _ordered_hashes(selected_names, module_hash)
        for name, expected_hash in pre_hashes:
            snapshots[name] = snapshot_module(name)
            snapshot_count += 1
            snapshotted_names.append(name)
            if module_hash(name) != expected_hash:
                raise RuntimeError(f"snapshot mutated module state: {name}")

        for name in selected_names:
            proposal = materialize_route_certificate(states[name], route_by_name[name])
            materialized[name] = proposal
            materialization_hash = states[name].full_hash(proposal)
            materialized_hashes.append((name, materialization_hash))
            materialization_count += 1
            gate = hard_gate(name, states[name], proposal)
            gate_results.append((name, gate))
            gate_count += 1
            if not gate.passed:
                status = "reject"
                raise _GateRejected(f"hard gate rejected {name}: {gate.reason}")

        if selected_names:
            global_gate_result = global_hard_gate(materialized)
            global_gate_count += 1
            if not global_gate_result.passed:
                status = "reject"
                raise _GateRejected(f"global hard gate rejected transaction: {global_gate_result.reason}")
        if _ordered_hashes(selected_names, module_hash) != pre_hashes:
            raise RuntimeError("materialization or hard gate mutated live module state")

        materialized_hash_by_name = dict(materialized_hashes)
        for name in selected_names:
            apply_materialized(name, materialized[name])
            apply_count += 1
            applied_names.append(name)
            if module_hash(name) != materialized_hash_by_name[name]:
                raise RuntimeError(f"applied module state differs from certified materialization: {name}")
            packed_kernel_audit(name, materialized[name])
            audit_count += 1
            audited_names.append(name)
            if module_hash(name) != materialized_hash_by_name[name]:
                raise RuntimeError(f"packed kernel audit changed certified module state: {name}")

        if selected_names:
            replay_count += 1
            true_terminal_end = float(true_terminal_risk(materialized))
            if not math.isfinite(true_terminal_end):
                raise RuntimeError("true terminal replay returned a non-finite value")
            for name in selected_names:
                if module_hash(name) != materialized_hash_by_name[name]:
                    raise RuntimeError(f"joint replay changed certified module state: {name}")
                if states[name].full_hash(materialized[name]) != materialized_hash_by_name[name]:
                    raise RuntimeError(f"joint replay mutated materialized proposal: {name}")
            if true_terminal_end > true_terminal_start + terminal_tolerance:
                status = "rollback"
                raise _ReplayRejected(
                    "joint replay exceeded terminal tolerance: "
                    f"start={true_terminal_start}, end={true_terminal_end}, tolerance={terminal_tolerance}"
                )
            status = "global_commit"
    except (_GateRejected, _ReplayRejected) as exc:
        failure = str(exc)
    except Exception as exc:
        status = "hard_fail"
        failure = repr(exc)
    finally:
        restore_errors: list[str] = []
        if status != "global_commit":
            for name in selected_names:
                if name not in snapshots:
                    continue
                try:
                    restore_module(name, snapshots[name])
                    restore_count += 1
                    restored_names.append(name)
                except Exception as exc:
                    restore_errors.append(f"{name}:{exc!r}")
        if restore_errors:
            status = "hard_fail"
            suffix = "restore_failed=" + ";".join(restore_errors)
            failure = f"{failure}; {suffix}" if failure else suffix

    try:
        post_hashes = _ordered_hashes(selected_names, module_hash)
    except Exception as exc:
        post_hashes = ()
        status = "hard_fail"
        suffix = f"post_hash_failed={exc!r}"
        failure = f"{failure}; {suffix}" if failure else suffix
    restored = pre_hashes == post_hashes
    if status != "global_commit" and not restored:
        status = "hard_fail"
        failure = f"{failure}; atomic_restore_hash_mismatch" if failure else "atomic_restore_hash_mismatch"
    if replay_count > plan.full_model_replay_budget or replay_count > 1:
        status = "hard_fail"
        failure = f"{failure}; replay_budget_exceeded" if failure else "replay_budget_exceeded"

    counts = TransactionCounts(
        selected_modules=len(selected_names),
        snapshots=snapshot_count,
        materializations=materialization_count,
        hard_gates=gate_count,
        global_hard_gates=global_gate_count,
        applies=apply_count,
        packed_kernel_audits=audit_count,
        full_model_replays=replay_count,
        restores=restore_count,
    )
    unsigned = GlobalTransactionReceipt(
        receipt_version=RECEIPT_VERSION,
        status=status,
        plan_hash=plan.plan_hash,
        route_universe_hash=plan.route_universe_hash,
        selected_route_hash=plan.selected_route_hash,
        selected_modules=selected_names,
        pre_module_hashes=pre_hashes,
        snapshotted_modules=tuple(snapshotted_names),
        materialized_hashes=tuple(materialized_hashes),
        hard_gate_results=tuple(gate_results),
        global_hard_gate_result=global_gate_result,
        applied_modules=tuple(applied_names),
        audited_modules=tuple(audited_names),
        restored_modules=tuple(restored_names),
        post_module_hashes=post_hashes,
        counts=counts,
        true_terminal_start=true_terminal_start,
        true_terminal_end=true_terminal_end,
        terminal_tolerance=terminal_tolerance,
        restored=restored,
        atomic_rollback_verified=bool(status != "global_commit" and restored),
        candidate_checkpoint_bytes=0,
        temporary_checkpoint_bytes=0,
        failure=failure,
        receipt_hash="",
    )
    return dataclasses.replace(unsigned, receipt_hash=global_transaction_receipt_hash(unsigned))
