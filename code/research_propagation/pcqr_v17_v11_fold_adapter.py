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
from research_propagation.pcqr_v11_module_router import RoutingLimits  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_fold_certified_projection import (  # type: ignore[import-untyped]
    FoldCertificate,
    FoldGroup,
    PhysicalEvent,
    solve_fold_certified_projection,
    validate_fold_certificate,
)


ADAPTER_VERSION = "pcqr_v17_v11_fold_adapter_v2"
_REL_TOL = 2e-6


@dataclass(frozen=True)
class V17V11ScaleMetadata:
    group_id: str
    scale_group_index: int
    realized_log_step: float
    storage_value: float
    storage_dtype: str
    dev_cost: float
    audit_cost: float


@dataclass(frozen=True)
class V17V11CodeMetadata:
    event_id: str
    code_index: int
    direction: int
    scale_group_index: int
    scale_state: int
    dev_cost: float
    audit_cost: float


@dataclass(frozen=True)
class V17V11FoldAdapterCertificate:
    version: str
    module_name: str
    source_current_hash: str
    anchor_hash: str
    anchor_spec_hash: str
    limits_hash: str
    code_budget: int
    scale_budget: int
    dev_target_step_hash: str
    audit_target_step_hash: str
    dev_metric_hash: str
    audit_metric_hash: str
    dev_mgda_direction_hash: str
    dev_mgda_combined_gradient_hash: str
    audit_mgda_direction_hash: str
    audit_mgda_combined_gradient_hash: str
    dev_statistics_contract: str
    audit_statistics_contract: str
    dev_statistics_hash: str
    audit_statistics_hash: str
    dev_fold_ids: tuple[str, ...]
    audit_fold_ids: tuple[str, ...]
    group_problem_hash: str
    fold_dev_profile_hash: str
    fold_audit_profile_hash: str
    fold_certificate_hash: str
    audit_epsilon: float
    max_frontier_states: int
    selected_code_indices: tuple[int, ...]
    selected_code_directions: tuple[int, ...]
    selected_scale_group_indices: tuple[int, ...]
    selected_scale_log_steps: tuple[float, ...]
    selected_scale_storage_values: tuple[float, ...]
    selected_scale_storage_dtype: str
    projected_qparam_step_hash: str
    realized_scale_step_hash: str
    dev_zero_objective: float
    dev_trial_objective: float
    dev_objective_delta: float
    dev_selected_profile_delta: float
    dev_objective_audit_abs_error: float
    audit_zero_objective: float
    audit_trial_objective: float
    audit_objective_delta: float
    audit_selected_profile_delta: float
    audit_objective_audit_abs_error: float
    fold_status: str
    fold_audit_gap_to_incumbent: float
    inner_certificate: Mapping[str, Any]
    certificate_hash: str


@dataclass(frozen=True)
class V17V11FoldAdapterResult:
    groups: tuple[FoldGroup, ...]
    fold_certificate: FoldCertificate
    code_metadata: tuple[V17V11CodeMetadata, ...]
    scale_metadata: tuple[V17V11ScaleMetadata, ...]
    certificate: V17V11FoldAdapterCertificate


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _tensor_list_hash(*tensors: torch.Tensor) -> str:
    return _canonical_hash([tensor_sha256(tensor.detach().cpu().float()) for tensor in tensors])


def _limits_hash(limits: RoutingLimits) -> str:
    return _canonical_hash(dataclasses.asdict(limits))


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def group_problem_hash(groups: Sequence[FoldGroup]) -> str:
    return _canonical_hash({"version": ADAPTER_VERSION, "groups": [dataclasses.asdict(group) for group in groups]})


def adapter_certificate_hash(certificate: V17V11FoldAdapterCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def _candidate_signed_scales(
    state: SliceState,
    dev_target_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    candidate = (state.current.scales.float() * torch.exp(dev_target_scale.float())).to(dtype=state.anchor_spec.scales.dtype)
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


def _scale_cost(
    *,
    metric: ArrowheadPullbackMetric,
    target_code: torch.Tensor,
    target_scale: torch.Tensor,
    scale_index: int,
    realized_scale_step: float,
) -> float:
    grouped_target_code = target_code.reshape_as(metric.c)
    cross_sum = torch.sum(metric.c.float() * grouped_target_code.float(), dim=2).reshape(-1)
    a_flat = metric.a.reshape(-1).float()
    target_flat = target_scale.reshape(-1).float()
    step = float(realized_scale_step)
    return float(
        (
            0.5 * a_flat[scale_index] * step * step
            - a_flat[scale_index] * step * target_flat[scale_index]
            - step * cross_sum[scale_index]
        ).item()
    )


def _validate_inputs(
    *,
    module_name: str,
    state: SliceState,
    dev_mgda: MGDAResult,
    audit_mgda: MGDAResult,
    dev_metric: ArrowheadPullbackMetric,
    audit_metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    dev_statistics_contract: str,
    audit_statistics_contract: str,
    dev_statistics_hash: str,
    audit_statistics_hash: str,
    dev_fold_ids: Sequence[str],
    audit_fold_ids: Sequence[str],
) -> None:
    if not module_name:
        raise ValueError("module_name must be non-empty")
    if not (dev_mgda.accepted and dev_mgda.common_descent):
        raise ValueError("development MGDA must be accepted common descent")
    if not (audit_mgda.accepted and audit_mgda.common_descent):
        raise ValueError("audit MGDA must be accepted common descent")
    if dev_metric.codes_shape != tuple(state.anchor_spec.codes.shape) or audit_metric.codes_shape != tuple(
        state.anchor_spec.codes.shape
    ):
        raise ValueError("metric code geometry does not match the quantized module")
    if dev_metric.scales_shape != tuple(state.anchor_spec.scales.shape) or audit_metric.scales_shape != tuple(
        state.anchor_spec.scales.shape
    ):
        raise ValueError("metric scale geometry does not match the quantized module")
    if dev_metric.group_size != audit_metric.group_size or dev_metric.group_size != state.anchor_spec.group_size:
        raise ValueError("metric group size does not match the quantized module")
    if limits.max_code_flips < 0 or limits.max_scale_groups < 0:
        raise ValueError("routing budgets must be non-negative")
    if not dev_statistics_contract or not audit_statistics_contract:
        raise ValueError("statistics contracts must be non-empty")
    if not _is_sha256(dev_statistics_hash) or not _is_sha256(audit_statistics_hash):
        raise ValueError("dev/audit statistics hashes must be canonical SHA-256")
    if dev_statistics_hash == audit_statistics_hash:
        raise ValueError("development and audit statistics hashes must be disjoint")
    if not dev_fold_ids or not audit_fold_ids:
        raise ValueError("development and audit fold identities must be non-empty")
    if any(not isinstance(fold_id, str) or not fold_id for fold_id in (*dev_fold_ids, *audit_fold_ids)):
        raise ValueError("fold identities must be non-empty strings")
    if len(set(dev_fold_ids)) != len(dev_fold_ids) or len(set(audit_fold_ids)) != len(audit_fold_ids):
        raise ValueError("fold identities must be unique within each split")
    if set(dev_fold_ids) & set(audit_fold_ids):
        raise ValueError("development and audit fold identities must be disjoint")
    state.assert_anchor_unchanged()


def _budgets(state: SliceState, limits: RoutingLimits) -> tuple[int, int]:
    code_count = int(state.anchor_spec.codes.numel())
    scale_count = int(state.anchor_spec.scales.numel())
    return (
        min(limits.max_code_flips, int(math.floor(limits.max_flip_fraction * code_count))),
        min(limits.max_scale_groups, int(math.floor(limits.max_scale_fraction * scale_count))),
    )


def _best_dev_event_arrays(
    *,
    state: SliceState,
    metric: ArrowheadPullbackMetric,
    target_code: torch.Tensor,
    scale_residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    current_codes = state.current.codes.long().reshape(-1)
    d_flat = metric.d.reshape(-1).float()
    c_flat = metric.c.reshape(-1).float()
    target_flat = target_code.reshape(-1).float()
    residual_flat = scale_residual.unsqueeze(-1).expand_as(metric.c).reshape(-1).float()
    legal_plus = current_codes < state.anchor_spec.qmax
    legal_minus = current_codes > state.anchor_spec.qmin
    best_cost = torch.zeros_like(target_flat)
    best_direction = torch.zeros_like(current_codes)
    for direction, legal_mask in ((-1, legal_minus), (1, legal_plus)):
        event = torch.full_like(target_flat, float(direction))
        cost = 0.5 * d_flat * (event.square() - 2.0 * event * target_flat) + c_flat * event * residual_flat
        take = legal_mask & (cost < best_cost)
        best_cost = torch.where(take, cost, best_cost)
        best_direction = torch.where(take, torch.full_like(best_direction, direction), best_direction)
    return best_cost, best_direction


def _cost_for_fixed_directions(
    *,
    metric: ArrowheadPullbackMetric,
    target_code: torch.Tensor,
    scale_residual: torch.Tensor,
    directions: torch.Tensor,
) -> torch.Tensor:
    event = directions.reshape(-1).float()
    target_flat = target_code.reshape(-1).float()
    residual_flat = scale_residual.unsqueeze(-1).expand_as(metric.c).reshape(-1).float()
    return (
        0.5 * metric.d.reshape(-1).float() * (event.square() - 2.0 * event * target_flat)
        + metric.c.reshape(-1).float() * event * residual_flat
    )


def construct_v17_groups_from_v11_twofold(
    *,
    module_name: str,
    state: SliceState,
    dev_mgda: MGDAResult,
    audit_mgda: MGDAResult,
    dev_metric: ArrowheadPullbackMetric,
    audit_metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    dev_statistics_contract: str,
    audit_statistics_contract: str,
    dev_statistics_hash: str,
    audit_statistics_hash: str,
    dev_fold_ids: Sequence[str],
    audit_fold_ids: Sequence[str],
) -> tuple[tuple[FoldGroup, ...], torch.Tensor, torch.Tensor, torch.Tensor, tuple[V17V11ScaleMetadata, ...]]:
    _validate_inputs(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=limits,
        dev_statistics_contract=dev_statistics_contract,
        audit_statistics_contract=audit_statistics_contract,
        dev_statistics_hash=dev_statistics_hash,
        audit_statistics_hash=audit_statistics_hash,
        dev_fold_ids=dev_fold_ids,
        audit_fold_ids=audit_fold_ids,
    )
    dev_target_step = bicardinality_clipped_target_step(
        dev_metric,
        dev_mgda,
        scale_alpha=limits.scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
    )
    audit_target_step = bicardinality_clipped_target_step(
        audit_metric,
        audit_mgda,
        scale_alpha=limits.scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
    )
    dev_target_code, dev_target_scale = dev_metric.split(dev_target_step)
    audit_target_code, audit_target_scale = audit_metric.split(audit_target_step)
    candidate_scales, realized_scale = _candidate_signed_scales(state, dev_target_scale)

    scale_group_size = int(dev_metric.group_size)
    scale_count = int(dev_metric.a.numel())
    realized_flat = realized_scale.reshape(-1).float()
    dev_off_cost, dev_off_direction = _best_dev_event_arrays(
        state=state,
        metric=dev_metric,
        target_code=dev_target_code,
        scale_residual=-dev_target_scale,
    )
    dev_on_cost, dev_on_direction = _best_dev_event_arrays(
        state=state,
        metric=dev_metric,
        target_code=dev_target_code,
        scale_residual=realized_scale - dev_target_scale,
    )
    audit_off_cost = _cost_for_fixed_directions(
        metric=audit_metric,
        target_code=audit_target_code,
        scale_residual=-audit_target_scale,
        directions=dev_off_direction,
    )
    audit_on_cost = _cost_for_fixed_directions(
        metric=audit_metric,
        target_code=audit_target_code,
        scale_residual=realized_scale - audit_target_scale,
        directions=dev_on_direction,
    )

    groups: list[FoldGroup] = []
    scale_metadata: list[V17V11ScaleMetadata] = []
    for scale_index in range(scale_count):
        first_code = scale_index * scale_group_size
        last_code = first_code + scale_group_size
        if last_code > int(dev_metric.d.numel()):
            raise ValueError("metric scale/code geometry is inconsistent")
        realized_step = float(realized_flat[scale_index].item())
        dev_scale_cost = _scale_cost(
            metric=dev_metric,
            target_code=dev_target_code,
            target_scale=dev_target_scale,
            scale_index=scale_index,
            realized_scale_step=realized_step,
        )
        audit_scale_cost = _scale_cost(
            metric=audit_metric,
            target_code=audit_target_code,
            target_scale=audit_target_scale,
            scale_index=scale_index,
            realized_scale_step=realized_step,
        )
        off_events: list[PhysicalEvent] = []
        on_events: list[PhysicalEvent] = []
        for code_index in range(first_code, last_code):
            for scale_state, dev_costs, directions, audit_costs, sink in (
                (0, dev_off_cost, dev_off_direction, audit_off_cost, off_events),
                (1, dev_on_cost, dev_on_direction, audit_on_cost, on_events),
            ):
                dev_cost = float(dev_costs[code_index].item())
                if dev_cost >= 0.0:
                    continue
                direction = int(directions[code_index].item())
                audit_cost = float(audit_costs[code_index].item())
                sink.append(
                    PhysicalEvent(
                        event_id=(
                            f"{module_name}:sg{scale_index:012d}:s{scale_state}:"
                            f"c{code_index:012d}:d{direction:+d}"
                        ),
                        code_index=code_index,
                        direction=direction,  # type: ignore[arg-type]
                        dev_cost=float(dev_cost),
                        audit_cost=float(audit_cost),
                    )
                )
        group_id = f"{module_name}:sg{scale_index:012d}"
        groups.append(
            FoldGroup(
                group_id=group_id,
                scale_dev_cost=dev_scale_cost,
                scale_audit_cost=audit_scale_cost,
                off_events=tuple(off_events),
                on_events=tuple(on_events),
            )
        )
        scale_metadata.append(
            V17V11ScaleMetadata(
                group_id=group_id,
                scale_group_index=scale_index,
                realized_log_step=realized_step,
                storage_value=float(candidate_scales.reshape(-1)[scale_index].item()),
                storage_dtype=str(candidate_scales.dtype),
                dev_cost=dev_scale_cost,
                audit_cost=audit_scale_cost,
            )
        )
    return tuple(groups), dev_target_step, audit_target_step, realized_scale, tuple(scale_metadata)


def _metadata_by_event(groups: Sequence[FoldGroup]) -> dict[str, V17V11CodeMetadata]:
    out: dict[str, V17V11CodeMetadata] = {}
    for group in groups:
        scale_group_index = int(group.group_id.rsplit("sg", 1)[1])
        for scale_state, events in ((0, group.off_events), (1, group.on_events)):
            for event in events:
                out[event.event_id] = V17V11CodeMetadata(
                    event_id=event.event_id,
                    code_index=event.code_index,
                    direction=int(event.direction),
                    scale_group_index=scale_group_index,
                    scale_state=scale_state,
                    dev_cost=float(event.dev_cost),
                    audit_cost=float(event.audit_cost),
                )
    return out


def _reconstruct_step_from_metadata(
    state: SliceState,
    code_metadata: Sequence[V17V11CodeMetadata],
    selected_scale_metadata: Sequence[V17V11ScaleMetadata],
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


def _certificate_from_mapping(payload: Mapping[str, Any]) -> V17V11FoldAdapterCertificate:
    return V17V11FoldAdapterCertificate(
        version=str(payload["version"]),
        module_name=str(payload["module_name"]),
        source_current_hash=str(payload["source_current_hash"]),
        anchor_hash=str(payload["anchor_hash"]),
        anchor_spec_hash=str(payload["anchor_spec_hash"]),
        limits_hash=str(payload["limits_hash"]),
        code_budget=int(payload["code_budget"]),
        scale_budget=int(payload["scale_budget"]),
        dev_target_step_hash=str(payload["dev_target_step_hash"]),
        audit_target_step_hash=str(payload["audit_target_step_hash"]),
        dev_metric_hash=str(payload["dev_metric_hash"]),
        audit_metric_hash=str(payload["audit_metric_hash"]),
        dev_mgda_direction_hash=str(payload["dev_mgda_direction_hash"]),
        dev_mgda_combined_gradient_hash=str(payload["dev_mgda_combined_gradient_hash"]),
        audit_mgda_direction_hash=str(payload["audit_mgda_direction_hash"]),
        audit_mgda_combined_gradient_hash=str(payload["audit_mgda_combined_gradient_hash"]),
        dev_statistics_contract=str(payload["dev_statistics_contract"]),
        audit_statistics_contract=str(payload["audit_statistics_contract"]),
        dev_statistics_hash=str(payload["dev_statistics_hash"]),
        audit_statistics_hash=str(payload["audit_statistics_hash"]),
        dev_fold_ids=tuple(str(x) for x in payload["dev_fold_ids"]),
        audit_fold_ids=tuple(str(x) for x in payload["audit_fold_ids"]),
        group_problem_hash=str(payload["group_problem_hash"]),
        fold_dev_profile_hash=str(payload["fold_dev_profile_hash"]),
        fold_audit_profile_hash=str(payload["fold_audit_profile_hash"]),
        fold_certificate_hash=str(payload["fold_certificate_hash"]),
        audit_epsilon=float(payload["audit_epsilon"]),
        max_frontier_states=int(payload["max_frontier_states"]),
        selected_code_indices=tuple(int(x) for x in payload["selected_code_indices"]),
        selected_code_directions=tuple(int(x) for x in payload["selected_code_directions"]),
        selected_scale_group_indices=tuple(int(x) for x in payload["selected_scale_group_indices"]),
        selected_scale_log_steps=tuple(float(x) for x in payload["selected_scale_log_steps"]),
        selected_scale_storage_values=tuple(float(x) for x in payload["selected_scale_storage_values"]),
        selected_scale_storage_dtype=str(payload["selected_scale_storage_dtype"]),
        projected_qparam_step_hash=str(payload["projected_qparam_step_hash"]),
        realized_scale_step_hash=str(payload["realized_scale_step_hash"]),
        dev_zero_objective=float(payload["dev_zero_objective"]),
        dev_trial_objective=float(payload["dev_trial_objective"]),
        dev_objective_delta=float(payload["dev_objective_delta"]),
        dev_selected_profile_delta=float(payload["dev_selected_profile_delta"]),
        dev_objective_audit_abs_error=float(payload["dev_objective_audit_abs_error"]),
        audit_zero_objective=float(payload["audit_zero_objective"]),
        audit_trial_objective=float(payload["audit_trial_objective"]),
        audit_objective_delta=float(payload["audit_objective_delta"]),
        audit_selected_profile_delta=float(payload["audit_selected_profile_delta"]),
        audit_objective_audit_abs_error=float(payload["audit_objective_audit_abs_error"]),
        fold_status=str(payload["fold_status"]),
        fold_audit_gap_to_incumbent=float(payload["fold_audit_gap_to_incumbent"]),
        inner_certificate=dict(payload["inner_certificate"]),
        certificate_hash=str(payload["certificate_hash"]),
    )


def solve_v11_with_v17_twofold_projection(
    *,
    module_name: str,
    state: SliceState,
    dev_mgda: MGDAResult,
    audit_mgda: MGDAResult,
    dev_metric: ArrowheadPullbackMetric,
    audit_metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    dev_statistics_contract: str,
    audit_statistics_contract: str,
    dev_statistics_hash: str,
    audit_statistics_hash: str,
    dev_fold_ids: Sequence[str],
    audit_fold_ids: Sequence[str],
    audit_epsilon: float = 0.0,
    max_frontier_states: int = 1_000_000,
) -> V17V11FoldAdapterResult:
    groups, dev_target_step, audit_target_step, _, scale_metadata = construct_v17_groups_from_v11_twofold(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=limits,
        dev_statistics_contract=dev_statistics_contract,
        audit_statistics_contract=audit_statistics_contract,
        dev_statistics_hash=dev_statistics_hash,
        audit_statistics_hash=audit_statistics_hash,
        dev_fold_ids=dev_fold_ids,
        audit_fold_ids=audit_fold_ids,
    )
    code_budget, scale_budget = _budgets(state, limits)
    fold = solve_fold_certified_projection(
        groups,
        code_budget=code_budget,
        scale_budget=scale_budget,
        audit_epsilon=audit_epsilon,
        max_frontier_states=max_frontier_states,
    )
    event_metadata = _metadata_by_event(groups)
    selected_code_metadata = tuple(
        sorted((event_metadata[event_id] for event_id in fold.selected.event_ids), key=lambda item: item.code_index)
    )
    scale_by_group = {item.group_id: item for item in scale_metadata}
    selected_scale_metadata = tuple(
        sorted((scale_by_group[group_id] for group_id in fold.selected.scale_group_ids), key=lambda item: item.scale_group_index)
    )
    projected_step, sparse_scale_step = _reconstruct_step_from_metadata(state, selected_code_metadata, selected_scale_metadata)

    dev_zero = arrowhead_quadratic_objective(dev_metric, torch.zeros_like(dev_target_step), dev_target_step)
    dev_trial = arrowhead_quadratic_objective(dev_metric, projected_step, dev_target_step)
    dev_delta = float(dev_trial - dev_zero)
    audit_zero = arrowhead_quadratic_objective(audit_metric, torch.zeros_like(audit_target_step), audit_target_step)
    audit_trial = arrowhead_quadratic_objective(audit_metric, projected_step, audit_target_step)
    audit_delta = float(audit_trial - audit_zero)
    for name, objective_delta, profile_delta, zero in (
        ("development", dev_delta, fold.selected.dev_cost, dev_zero),
        ("audit", audit_delta, fold.selected.audit_cost, audit_zero),
    ):
        tolerance = _REL_TOL * max(abs(objective_delta), abs(profile_delta), abs(zero), 1.0)
        if not math.isclose(objective_delta, profile_delta, rel_tol=_REL_TOL, abs_tol=tolerance):
            raise RuntimeError(
                f"selected {name} profile costs do not reproduce the full arrowhead objective delta: "
                f"objective={objective_delta}, profile={profile_delta}"
            )
    storage_dtypes = {item.storage_dtype for item in selected_scale_metadata}
    storage_dtype = next(iter(storage_dtypes)) if len(storage_dtypes) == 1 else str(state.current.scales.dtype)
    unsigned = V17V11FoldAdapterCertificate(
        version=ADAPTER_VERSION,
        module_name=module_name,
        source_current_hash=state.current_hash(),
        anchor_hash=state.anchor_hash(),
        anchor_spec_hash=state.anchor_spec.spec_hash(),
        limits_hash=_limits_hash(limits),
        code_budget=code_budget,
        scale_budget=scale_budget,
        dev_target_step_hash=tensor_sha256(dev_target_step),
        audit_target_step_hash=tensor_sha256(audit_target_step),
        dev_metric_hash=_tensor_list_hash(dev_metric.d, dev_metric.c, dev_metric.a),
        audit_metric_hash=_tensor_list_hash(audit_metric.d, audit_metric.c, audit_metric.a),
        dev_mgda_direction_hash=tensor_sha256(dev_mgda.direction),
        dev_mgda_combined_gradient_hash=tensor_sha256(dev_mgda.combined_gradient),
        audit_mgda_direction_hash=tensor_sha256(audit_mgda.direction),
        audit_mgda_combined_gradient_hash=tensor_sha256(audit_mgda.combined_gradient),
        dev_statistics_contract=dev_statistics_contract,
        audit_statistics_contract=audit_statistics_contract,
        dev_statistics_hash=dev_statistics_hash,
        audit_statistics_hash=audit_statistics_hash,
        dev_fold_ids=tuple(dev_fold_ids),
        audit_fold_ids=tuple(audit_fold_ids),
        group_problem_hash=group_problem_hash(groups),
        fold_dev_profile_hash=fold.dev_profile_hash,
        fold_audit_profile_hash=fold.audit_profile_hash,
        fold_certificate_hash=fold.certificate_hash,
        audit_epsilon=float(audit_epsilon),
        max_frontier_states=int(max_frontier_states),
        selected_code_indices=tuple(item.code_index for item in selected_code_metadata),
        selected_code_directions=tuple(item.direction for item in selected_code_metadata),
        selected_scale_group_indices=tuple(item.scale_group_index for item in selected_scale_metadata),
        selected_scale_log_steps=tuple(item.realized_log_step for item in selected_scale_metadata),
        selected_scale_storage_values=tuple(item.storage_value for item in selected_scale_metadata),
        selected_scale_storage_dtype=storage_dtype,
        projected_qparam_step_hash=tensor_sha256(projected_step),
        realized_scale_step_hash=tensor_sha256(sparse_scale_step),
        dev_zero_objective=float(dev_zero),
        dev_trial_objective=float(dev_trial),
        dev_objective_delta=dev_delta,
        dev_selected_profile_delta=float(fold.selected.dev_cost),
        dev_objective_audit_abs_error=float(abs(dev_delta - fold.selected.dev_cost)),
        audit_zero_objective=float(audit_zero),
        audit_trial_objective=float(audit_trial),
        audit_objective_delta=audit_delta,
        audit_selected_profile_delta=float(fold.selected.audit_cost),
        audit_objective_audit_abs_error=float(abs(audit_delta - fold.selected.audit_cost)),
        fold_status=fold.status,
        fold_audit_gap_to_incumbent=float(fold.audit_gap_to_incumbent),
        inner_certificate=dataclasses.asdict(fold),
        certificate_hash="",
    )
    certificate = dataclasses.replace(unsigned, certificate_hash=adapter_certificate_hash(unsigned))
    return V17V11FoldAdapterResult(
        groups=groups,
        fold_certificate=fold,
        code_metadata=selected_code_metadata,
        scale_metadata=selected_scale_metadata,
        certificate=certificate,
    )


def reconstruct_v17_v11_qparam_step(
    state: SliceState,
    certificate: V17V11FoldAdapterCertificate | Mapping[str, Any],
) -> torch.Tensor:
    observed = _certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.version != ADAPTER_VERSION:
        raise ValueError("adapter certificate version mismatch")
    if observed.certificate_hash != adapter_certificate_hash(observed):
        raise ValueError("adapter certificate hash mismatch")
    if observed.source_current_hash != state.current_hash():
        raise ValueError("adapter certificate source current hash mismatch")
    code_metadata = tuple(
        V17V11CodeMetadata(
            event_id=f"selected:{index}",
            code_index=index,
            direction=direction,
            scale_group_index=-1,
            scale_state=-1,
            dev_cost=0.0,
            audit_cost=0.0,
        )
        for index, direction in zip(observed.selected_code_indices, observed.selected_code_directions, strict=True)
    )
    scale_metadata = tuple(
        V17V11ScaleMetadata(
            group_id=f"selected:sg{index}",
            scale_group_index=index,
            realized_log_step=step,
            storage_value=value,
            storage_dtype=observed.selected_scale_storage_dtype,
            dev_cost=0.0,
            audit_cost=0.0,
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


def validate_v17_v11_fold_adapter_certificate(
    certificate: V17V11FoldAdapterCertificate | Mapping[str, Any],
    *,
    module_name: str,
    state: SliceState,
    dev_mgda: MGDAResult,
    audit_mgda: MGDAResult,
    dev_metric: ArrowheadPullbackMetric,
    audit_metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    dev_statistics_contract: str,
    audit_statistics_contract: str,
    dev_statistics_hash: str,
    audit_statistics_hash: str,
    dev_fold_ids: Sequence[str],
    audit_fold_ids: Sequence[str],
    audit_epsilon: float = 0.0,
    max_frontier_states: int = 1_000_000,
) -> V17V11FoldAdapterCertificate:
    observed = _certificate_from_mapping(certificate) if isinstance(certificate, Mapping) else certificate
    if observed.certificate_hash != adapter_certificate_hash(observed):
        raise ValueError("adapter certificate hash mismatch")
    rebuilt = solve_v11_with_v17_twofold_projection(
        module_name=module_name,
        state=state,
        dev_mgda=dev_mgda,
        audit_mgda=audit_mgda,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        limits=limits,
        dev_statistics_contract=dev_statistics_contract,
        audit_statistics_contract=audit_statistics_contract,
        dev_statistics_hash=dev_statistics_hash,
        audit_statistics_hash=audit_statistics_hash,
        dev_fold_ids=dev_fold_ids,
        audit_fold_ids=audit_fold_ids,
        audit_epsilon=audit_epsilon,
        max_frontier_states=max_frontier_states,
    )
    validate_fold_certificate(rebuilt.fold_certificate, rebuilt.groups)
    if observed != rebuilt.certificate:
        raise ValueError("adapter certificate differs from independent rebuild")
    return observed
