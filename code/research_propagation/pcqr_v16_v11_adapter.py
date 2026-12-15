from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    ArrowheadPullbackMetric,
    MGDAResult,
    SliceState,
    arrowhead_quadratic_objective,
    bicardinality_clipped_target_step,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import DIRECT_STATISTICS_CONTRACT, RoutingLimits  # type: ignore[import-untyped]
from research_propagation.pcqr_v16_joint_bicardinality import (  # type: ignore[import-untyped]
    CodeEvent,
    GroupProblem,
    JointCertificate,
    problem_hash,
    solve_joint_bicardinality,
    validate_joint_certificate,
)


ADAPTER_VERSION = "pcqr_v16_v11_adapter_v2"
_REL_TOL = 2e-6


@dataclass(frozen=True)
class V11ScaleMetadata:
    group_id: str
    scale_group_index: int
    realized_log_step: float
    storage_value: float
    storage_dtype: str


@dataclass(frozen=True)
class V11CodeMetadata:
    event_id: str
    code_index: int
    direction: int
    scale_group_index: int
    scale_state: int
    cost: float


@dataclass(frozen=True)
class V16V11AdapterCertificate:
    version: str
    module_name: str
    source_current_hash: str
    anchor_hash: str
    anchor_spec_hash: str
    target_step_hash: str
    metric_hash: str
    mgda_direction_hash: str
    mgda_combined_gradient_hash: str
    statistics_reduction_contract: str
    routing_statistics_hash: str | None
    limits_hash: str
    code_budget: int
    scale_budget: int
    screen_tol: float
    group_problem_hash: str
    v16_certificate_hash: str
    selected_code_indices: tuple[int, ...]
    selected_code_directions: tuple[int, ...]
    selected_scale_group_indices: tuple[int, ...]
    selected_scale_log_steps: tuple[float, ...]
    selected_scale_storage_values: tuple[float, ...]
    selected_scale_storage_dtype: str
    projected_qparam_step_hash: str
    realized_scale_step_hash: str
    zero_objective: float
    surrogate_trial_objective: float
    surrogate_objective_delta: float
    selected_increment_delta: float
    objective_audit_abs_error: float
    v16_incumbent_delta: float
    v16_joint_improvement_over_incumbent: float
    certificate_hash: str


@dataclass(frozen=True)
class V16V11AdapterResult:
    groups: tuple[GroupProblem, ...]
    v16_certificate: JointCertificate
    code_metadata: tuple[V11CodeMetadata, ...]
    scale_metadata: tuple[V11ScaleMetadata, ...]
    certificate: V16V11AdapterCertificate


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _tensor_list_hash(*tensors: torch.Tensor) -> str:
    return _canonical_hash([tensor_sha256(tensor.detach().cpu().float()) for tensor in tensors])


def _limits_hash(limits: RoutingLimits) -> str:
    return _canonical_hash(dataclasses.asdict(limits))


def adapter_certificate_hash(certificate: V16V11AdapterCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def _validate_inputs(
    *,
    module_name: str,
    state: SliceState,
    mgda: MGDAResult,
    metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    statistics_reduction_contract: str,
    routing_statistics_hash: str | None,
) -> None:
    if not module_name:
        raise ValueError("module_name must be non-empty")
    if not (mgda.accepted and mgda.common_descent):
        raise ValueError("V11→V16 adapter requires accepted common-descent MGDA")
    if not statistics_reduction_contract:
        raise ValueError("statistics_reduction_contract must be non-empty")
    if statistics_reduction_contract == DIRECT_STATISTICS_CONTRACT and routing_statistics_hash is not None:
        raise ValueError("direct statistics contract must not claim a routing statistics hash")
    if statistics_reduction_contract != DIRECT_STATISTICS_CONTRACT:
        if (
            routing_statistics_hash is None
            or len(routing_statistics_hash) != 64
            or any(character not in "0123456789abcdef" for character in routing_statistics_hash)
        ):
            raise ValueError("non-direct statistics contract requires a canonical routing statistics hash")
    state.assert_anchor_unchanged()
    if metric.codes_shape != tuple(state.anchor_spec.codes.shape):
        raise ValueError("metric code geometry does not match the quantized module")
    if metric.scales_shape != tuple(state.anchor_spec.scales.shape):
        raise ValueError("metric scale geometry does not match the quantized module")
    # Touch limits validation through the frozen dataclass invariants and silence linters about unused.
    if limits.max_code_flips < 0 or limits.max_scale_groups < 0:
        raise ValueError("routing budgets must be non-negative")


def _candidate_signed_scales(
    state: SliceState,
    target_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    candidate = (state.current.scales.float() * torch.exp(target_scale.float())).to(dtype=state.anchor_spec.scales.dtype)
    candidate_float = candidate.float()
    current_float = state.current.scales.float()
    if not torch.isfinite(candidate_float).all() or torch.any(candidate_float == 0):
        raise ValueError("candidate scales must be finite and nonzero")
    if torch.any(torch.sign(candidate_float) != torch.sign(current_float)):
        raise ValueError("candidate scales must preserve current scale signs")
    ratio = candidate_float / current_float
    if not torch.isfinite(ratio).all() or torch.any(ratio <= 0):
        raise ValueError("candidate/current scale ratios must be positive and finite")
    realized = torch.log(ratio)
    if not torch.isfinite(realized).all():
        raise ValueError("realized scale steps must be finite")
    return candidate, realized


def _event_cost(
    *,
    direction: int,
    d_value: float,
    c_value: float,
    target_code: float,
    scale_step: float,
    target_scale: float,
) -> float:
    event = float(direction)
    return float(0.5 * d_value * (event * event - 2.0 * event * target_code) + c_value * event * (scale_step - target_scale))


def _best_legal_event(
    *,
    module_name: str,
    scale_group_index: int,
    scale_state: int,
    code_index: int,
    current_code: int,
    qmin: int,
    qmax: int,
    d_value: float,
    c_value: float,
    target_code: float,
    scale_step: float,
    target_scale: float,
) -> CodeEvent | None:
    candidates: list[CodeEvent] = []
    for direction in (-1, 1):
        if direction == -1 and current_code <= qmin:
            continue
        if direction == 1 and current_code >= qmax:
            continue
        cost = _event_cost(
            direction=direction,
            d_value=d_value,
            c_value=c_value,
            target_code=target_code,
            scale_step=scale_step,
            target_scale=target_scale,
        )
        candidates.append(
            CodeEvent(
                event_id=(
                    f"{module_name}:sg{scale_group_index:012d}:s{scale_state}:"
                    f"c{code_index:012d}:d{direction:+d}"
                ),
                code_index=int(code_index),
                direction=direction,  # type: ignore[arg-type]
                cost=cost,
            )
        )
    if not candidates:
        return None
    best = min(candidates, key=lambda event: (event.cost, 0 if event.direction == -1 else 1))
    if best.cost >= 0.0:
        return None
    return best


def _best_event_arrays(
    *,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    target_code: torch.Tensor,
    scale_residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce V11's float32 direction collapse for every physical coordinate."""

    current_codes = state.current.codes.long().reshape(-1)
    d_flat = metric.d.reshape(-1).float()
    c_flat = metric.c.reshape(-1).float()
    target_code_flat = target_code.reshape(-1).float()
    residual_flat = scale_residual.unsqueeze(-1).expand_as(metric.c).reshape(-1).float()
    legal_plus = current_codes < state.anchor_spec.qmax
    legal_minus = current_codes > state.anchor_spec.qmin
    best_increment = torch.zeros_like(target_code_flat)
    best_event = torch.zeros_like(current_codes)
    for direction, legal_mask in ((-1, legal_minus), (1, legal_plus)):
        event = torch.full_like(target_code_flat, float(direction))
        increment = (
            0.5 * d_flat * (event.square() - 2.0 * event * target_code_flat)
            + c_flat * event * residual_flat
        )
        take = legal_mask & (increment < best_increment)
        best_increment = torch.where(take, increment, best_increment)
        best_event = torch.where(take, torch.full_like(best_event, direction), best_event)
    return best_increment, best_event


def construct_v16_groups_from_v11(
    *,
    module_name: str,
    state: SliceState,
    mgda: MGDAResult,
    metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    statistics_reduction_contract: str = DIRECT_STATISTICS_CONTRACT,
    routing_statistics_hash: str | None = None,
) -> tuple[tuple[GroupProblem, ...], torch.Tensor, tuple[V11ScaleMetadata, ...]]:
    """Convert a V11 arrowhead local projection into V16 group profiles.

    The decomposition is exact relative to V11's clipped target: each group has
    one scale activation cost and state-conditioned one-step code events whose
    summed cost equals the full arrowhead objective delta for the selected sparse
    qparam step.
    """

    _validate_inputs(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
        statistics_reduction_contract=statistics_reduction_contract,
        routing_statistics_hash=routing_statistics_hash,
    )
    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=limits.scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
    )
    target_code, target_scale = metric.split(target_step)
    candidate_scales, realized_scale = _candidate_signed_scales(state, target_scale)

    realized_flat = realized_scale.reshape(-1).float()
    grouped_target_code = target_code.reshape_as(metric.c)
    cross_sum = torch.sum(metric.c.float() * grouped_target_code.float(), dim=2)
    scale_costs = (
        0.5 * metric.a.float() * realized_scale.square()
        - metric.a.float() * realized_scale * target_scale
        - realized_scale * cross_sum
    ).reshape(-1)
    off_increment, off_direction = _best_event_arrays(
        state=state,
        metric=metric,
        target_code=target_code,
        scale_residual=-target_scale,
    )
    on_increment, on_direction = _best_event_arrays(
        state=state,
        metric=metric,
        target_code=target_code,
        scale_residual=realized_scale - target_scale,
    )
    scale_group_size = int(metric.group_size)
    scale_count = int(metric.a.numel())
    groups: list[GroupProblem] = []
    scale_metadata: list[V11ScaleMetadata] = []
    for scale_index in range(scale_count):
        first_code = scale_index * scale_group_size
        last_code = first_code + scale_group_size
        if last_code > int(metric.d.numel()):
            raise ValueError("metric scale/code geometry is inconsistent")
        scale_step = float(realized_flat[scale_index].item())
        scale_activation_cost = float(scale_costs[scale_index].item())
        off_events: list[CodeEvent] = []
        on_events: list[CodeEvent] = []
        for code_index in range(first_code, last_code):
            for scale_state, costs, directions, sink in (
                (0, off_increment, off_direction, off_events),
                (1, on_increment, on_direction, on_events),
            ):
                cost = float(costs[code_index].item())
                direction = int(directions[code_index].item())
                if cost < 0.0:
                    sink.append(
                        CodeEvent(
                            event_id=(
                                f"{module_name}:sg{scale_index:012d}:s{scale_state}:"
                                f"c{code_index:012d}:d{direction:+d}"
                            ),
                            code_index=code_index,
                            direction=direction,  # type: ignore[arg-type]
                            cost=cost,
                        )
                    )
        group_id = f"{module_name}:sg{scale_index:012d}"
        groups.append(
            GroupProblem(
                group_id=group_id,
                scale_activation_cost=scale_activation_cost,
                off_events=tuple(off_events),
                on_events=tuple(on_events),
            )
        )
        scale_metadata.append(
            V11ScaleMetadata(
                group_id=group_id,
                scale_group_index=scale_index,
                realized_log_step=scale_step,
                storage_value=float(candidate_scales.reshape(-1)[scale_index].item()),
                storage_dtype=str(candidate_scales.dtype),
            )
        )
    return tuple(groups), target_step, tuple(scale_metadata)


def _budgets(state: SliceState, limits: RoutingLimits) -> tuple[int, int]:
    code_count = int(state.anchor_spec.codes.numel())
    scale_count = int(state.anchor_spec.scales.numel())
    return (
        min(limits.max_code_flips, int(math.floor(limits.max_flip_fraction * code_count))),
        min(limits.max_scale_groups, int(math.floor(limits.max_scale_fraction * scale_count))),
    )


def _metadata_by_event(groups: Sequence[GroupProblem]) -> dict[str, V11CodeMetadata]:
    out: dict[str, V11CodeMetadata] = {}
    for group in groups:
        scale_group_index = int(group.group_id.rsplit("sg", 1)[1])
        for scale_state, events in ((0, group.off_events), (1, group.on_events)):
            for event in events:
                out[event.event_id] = V11CodeMetadata(
                    event_id=event.event_id,
                    code_index=event.code_index,
                    direction=int(event.direction),
                    scale_group_index=scale_group_index,
                    scale_state=scale_state,
                    cost=float(event.cost),
                )
    return out


def _reconstruct_step_from_metadata(
    state: SliceState,
    code_metadata: Sequence[V11CodeMetadata],
    selected_scale_metadata: Sequence[V11ScaleMetadata],
) -> tuple[torch.Tensor, torch.Tensor]:
    code = torch.zeros_like(state.current.codes, dtype=torch.float32)
    scale = torch.zeros_like(state.current.scales, dtype=torch.float32)
    flat_code = code.reshape(-1)
    flat_scale = scale.reshape(-1)
    for item in code_metadata:
        if not (0 <= item.code_index < flat_code.numel()) or item.direction not in (-1, 1):
            raise ValueError("selected code metadata is out of range")
        flat_code[item.code_index] = float(item.direction)
    for scale_item in selected_scale_metadata:
        if not (0 <= scale_item.scale_group_index < flat_scale.numel()):
            raise ValueError("selected scale metadata is out of range")
        flat_scale[scale_item.scale_group_index] = float(scale_item.realized_log_step)
    return torch.cat([code.reshape(-1), scale.reshape(-1)]), scale


def _certificate_from_mapping(payload: Mapping[str, Any]) -> V16V11AdapterCertificate:
    return V16V11AdapterCertificate(
        version=str(payload["version"]),
        module_name=str(payload["module_name"]),
        source_current_hash=str(payload["source_current_hash"]),
        anchor_hash=str(payload["anchor_hash"]),
        anchor_spec_hash=str(payload["anchor_spec_hash"]),
        target_step_hash=str(payload["target_step_hash"]),
        metric_hash=str(payload["metric_hash"]),
        mgda_direction_hash=str(payload["mgda_direction_hash"]),
        mgda_combined_gradient_hash=str(payload["mgda_combined_gradient_hash"]),
        statistics_reduction_contract=str(payload["statistics_reduction_contract"]),
        routing_statistics_hash=None
        if payload["routing_statistics_hash"] is None
        else str(payload["routing_statistics_hash"]),
        limits_hash=str(payload["limits_hash"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        screen_tol=float(payload["screen_tol"]),
        group_problem_hash=str(payload["group_problem_hash"]),
        v16_certificate_hash=str(payload["v16_certificate_hash"]),
        selected_code_indices=tuple(int(x) for x in payload["selected_code_indices"]),
        selected_code_directions=tuple(int(x) for x in payload["selected_code_directions"]),
        selected_scale_group_indices=tuple(int(x) for x in payload["selected_scale_group_indices"]),
        selected_scale_log_steps=tuple(float(x) for x in payload["selected_scale_log_steps"]),
        selected_scale_storage_values=tuple(float(x) for x in payload["selected_scale_storage_values"]),
        selected_scale_storage_dtype=str(payload["selected_scale_storage_dtype"]),
        projected_qparam_step_hash=str(payload["projected_qparam_step_hash"]),
        realized_scale_step_hash=str(payload["realized_scale_step_hash"]),
        zero_objective=float(payload["zero_objective"]),
        surrogate_trial_objective=float(payload["surrogate_trial_objective"]),
        surrogate_objective_delta=float(payload["surrogate_objective_delta"]),
        selected_increment_delta=float(payload["selected_increment_delta"]),
        objective_audit_abs_error=float(payload["objective_audit_abs_error"]),
        v16_incumbent_delta=float(payload["v16_incumbent_delta"]),
        v16_joint_improvement_over_incumbent=float(payload["v16_joint_improvement_over_incumbent"]),
        certificate_hash=str(payload["certificate_hash"]),
    )


def solve_v11_with_v16_joint_projection(
    *,
    module_name: str,
    state: SliceState,
    mgda: MGDAResult,
    metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    screen_tol: float = 1e-9,
    statistics_reduction_contract: str = DIRECT_STATISTICS_CONTRACT,
    routing_statistics_hash: str | None = None,
) -> V16V11AdapterResult:
    groups, target_step, scale_metadata = construct_v16_groups_from_v11(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
        statistics_reduction_contract=statistics_reduction_contract,
        routing_statistics_hash=routing_statistics_hash,
    )
    code_budget, scale_budget = _budgets(state, limits)
    v16 = solve_joint_bicardinality(groups, code_budget=code_budget, scale_budget=scale_budget, screen_tol=screen_tol)
    event_metadata = _metadata_by_event(groups)
    selected_code_metadata = tuple(sorted((event_metadata[event_id] for event_id in v16.dp_optimum.event_ids), key=lambda x: x.code_index))
    if tuple(item.code_index for item in selected_code_metadata) != tuple(sorted(v16.dp_optimum.code_indices)):
        raise RuntimeError("V16 selected event identities disagree with their physical code indices")
    scale_by_group = {item.group_id: item for item in scale_metadata}
    selected_scale_metadata = tuple(
        sorted((scale_by_group[group_id] for group_id in v16.dp_optimum.scale_group_ids), key=lambda x: x.scale_group_index)
    )
    projected_step, sparse_scale_step = _reconstruct_step_from_metadata(state, selected_code_metadata, selected_scale_metadata)
    zero_objective = arrowhead_quadratic_objective(metric, torch.zeros_like(target_step), target_step)
    trial_objective = arrowhead_quadratic_objective(metric, projected_step, target_step)
    objective_delta = float(trial_objective - zero_objective)
    selected_increment_delta = float(v16.dp_optimum.objective)
    tolerance = _REL_TOL * max(abs(objective_delta), abs(selected_increment_delta), abs(zero_objective), 1.0)
    audit_error = abs(objective_delta - selected_increment_delta)
    if not math.isclose(objective_delta, selected_increment_delta, rel_tol=_REL_TOL, abs_tol=tolerance):
        raise RuntimeError(
            "V16 selected local costs do not reproduce the full V11 arrowhead objective delta: "
            f"objective={objective_delta}, increments={selected_increment_delta}"
        )
    storage_dtypes = {item.storage_dtype for item in selected_scale_metadata}
    storage_dtype = next(iter(storage_dtypes)) if len(storage_dtypes) == 1 else str(state.current.scales.dtype)
    unsigned = V16V11AdapterCertificate(
        version=ADAPTER_VERSION,
        module_name=module_name,
        source_current_hash=state.current_hash(),
        anchor_hash=state.anchor_hash(),
        anchor_spec_hash=state.anchor_spec.spec_hash(),
        target_step_hash=tensor_sha256(target_step),
        metric_hash=_tensor_list_hash(metric.d, metric.c, metric.a),
        mgda_direction_hash=tensor_sha256(mgda.direction),
        mgda_combined_gradient_hash=tensor_sha256(mgda.combined_gradient),
        statistics_reduction_contract=statistics_reduction_contract,
        routing_statistics_hash=routing_statistics_hash,
        limits_hash=_limits_hash(limits),
        code_budget=code_budget,
        scale_budget=scale_budget,
        screen_tol=float(screen_tol),
        group_problem_hash=problem_hash(groups, code_budget=code_budget, scale_budget=scale_budget),
        v16_certificate_hash=v16.certificate_hash,
        selected_code_indices=tuple(item.code_index for item in selected_code_metadata),
        selected_code_directions=tuple(item.direction for item in selected_code_metadata),
        selected_scale_group_indices=tuple(item.scale_group_index for item in selected_scale_metadata),
        selected_scale_log_steps=tuple(item.realized_log_step for item in selected_scale_metadata),
        selected_scale_storage_values=tuple(item.storage_value for item in selected_scale_metadata),
        selected_scale_storage_dtype=storage_dtype,
        projected_qparam_step_hash=tensor_sha256(projected_step),
        realized_scale_step_hash=tensor_sha256(sparse_scale_step),
        zero_objective=float(zero_objective),
        surrogate_trial_objective=float(trial_objective),
        surrogate_objective_delta=objective_delta,
        selected_increment_delta=selected_increment_delta,
        objective_audit_abs_error=float(audit_error),
        v16_incumbent_delta=float(v16.incumbent.objective),
        v16_joint_improvement_over_incumbent=float(v16.incumbent.objective - v16.dp_optimum.objective),
        certificate_hash="",
    )
    certificate = dataclasses.replace(unsigned, certificate_hash=adapter_certificate_hash(unsigned))
    return V16V11AdapterResult(
        groups=groups,
        v16_certificate=v16,
        code_metadata=selected_code_metadata,
        scale_metadata=selected_scale_metadata,
        certificate=certificate,
    )


def reconstruct_v16_v11_qparam_step(state: SliceState, certificate: V16V11AdapterCertificate | Mapping[str, Any]) -> torch.Tensor:
    observed = _certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.version != ADAPTER_VERSION:
        raise ValueError("adapter certificate version mismatch")
    if observed.certificate_hash != adapter_certificate_hash(observed):
        raise ValueError("adapter certificate hash mismatch")
    if observed.source_current_hash != state.current_hash():
        raise ValueError("adapter certificate source current hash mismatch")
    code_metadata = tuple(
        V11CodeMetadata(
            event_id=f"selected:{index}",
            code_index=index,
            direction=direction,
            scale_group_index=-1,
            scale_state=-1,
            cost=0.0,
        )
        for index, direction in zip(observed.selected_code_indices, observed.selected_code_directions, strict=True)
    )
    scale_metadata = tuple(
        V11ScaleMetadata(
            group_id=f"selected:sg{index}",
            scale_group_index=index,
            realized_log_step=step,
            storage_value=value,
            storage_dtype=observed.selected_scale_storage_dtype,
        )
        for index, step, value in zip(
            observed.selected_scale_group_indices,
            observed.selected_scale_log_steps,
            observed.selected_scale_storage_values,
            strict=True,
        )
    )
    projected, _ = _reconstruct_step_from_metadata(state, code_metadata, scale_metadata)
    if tensor_sha256(projected) != observed.projected_qparam_step_hash:
        raise ValueError("adapter certificate projected step hash mismatch")
    return projected


def validate_v16_v11_adapter_certificate(
    certificate: V16V11AdapterCertificate | Mapping[str, Any],
    *,
    module_name: str,
    state: SliceState,
    mgda: MGDAResult,
    metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    screen_tol: float = 1e-9,
    statistics_reduction_contract: str = DIRECT_STATISTICS_CONTRACT,
    routing_statistics_hash: str | None = None,
) -> V16V11AdapterCertificate:
    observed = _certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.certificate_hash != adapter_certificate_hash(observed):
        raise ValueError("adapter certificate hash mismatch")
    rebuilt = solve_v11_with_v16_joint_projection(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
        screen_tol=screen_tol,
        statistics_reduction_contract=statistics_reduction_contract,
        routing_statistics_hash=routing_statistics_hash,
    )
    validate_joint_certificate(rebuilt.v16_certificate, rebuilt.groups)
    if observed != rebuilt.certificate:
        raise ValueError("adapter certificate differs from independent rebuild")
    return observed
