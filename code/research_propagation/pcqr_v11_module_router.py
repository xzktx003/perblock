#!/usr/bin/env python3
"""AIR-PCQR V11 pre-hard-QDQ module router.

The router reproduces the V10.2 sequential bi-cardinality support selection in
quantizer coordinates, but deliberately stops before constructing any hard
weight tensor.  Each certificate retains only sparse support metadata, scalar
audits, and hashes of the discarded dense analytic tensors.

The certificate proves equivalence only for the fixed local surrogate and
projection rule.  A negative surrogate delta is not a held-out or true-NLL
claim; selected modules still require exact hard gates and one joint replay.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence

import torch

from research_propagation.pareto_code_proximal_refinement import (
    ArrowheadPullbackMetric,
    MGDAResult,
    SliceState,
    arrowhead_quadratic_objective,
    bicardinality_clipped_target_step,
    group_arrowhead_pullback_metric,
    reconstruction_gradients,
    scale_invariant_two_objective_mgda_metric,
    tensor_sha256,
    terminal_weight_gradients,
)


ROUTER_VERSION = "air_pcqr_v11_pre_hard_qdq_router_v1"
DIRECT_STATISTICS_CONTRACT = "direct_dense_statistics_v1"


@dataclasses.dataclass(frozen=True)
class RoutingLimits:
    max_code_flips: int
    max_flip_fraction: float
    max_scale_groups: int
    max_scale_fraction: float
    max_abs_log_scale_step: float
    scale_alpha: float

    def __post_init__(self) -> None:
        if self.max_code_flips < 0 or self.max_scale_groups < 0:
            raise ValueError("absolute routing budgets must be non-negative")
        if not (0 <= self.max_flip_fraction <= 1) or not math.isfinite(self.max_flip_fraction):
            raise ValueError("max_flip_fraction must be finite and in [0, 1]")
        if not (0 <= self.max_scale_fraction <= 1) or not math.isfinite(self.max_scale_fraction):
            raise ValueError("max_scale_fraction must be finite and in [0, 1]")
        if self.max_abs_log_scale_step < 0 or not math.isfinite(self.max_abs_log_scale_step):
            raise ValueError("max_abs_log_scale_step must be finite and non-negative")
        if self.scale_alpha < 0 or not math.isfinite(self.scale_alpha):
            raise ValueError("scale_alpha must be finite and non-negative")


@dataclasses.dataclass(frozen=True)
class BicardinalityRouteCertificate:
    router_version: str
    module_name: str
    source_current_hash: str
    anchor_spec_hash: str
    limits: RoutingLimits
    code_budget: int
    scale_budget: int
    selected_code_indices: tuple[int, ...]
    selected_code_directions: tuple[int, ...]
    selected_scale_group_indices: tuple[int, ...]
    selected_scale_log_steps: tuple[float, ...]
    selected_scale_storage_values: tuple[float, ...]
    selected_scale_storage_dtype: str
    touched_code_budget_boundary: bool
    touched_scale_budget_boundary: bool
    target_step_hash: str
    projected_qparam_step_hash: str
    realized_scale_step_hash: str
    scale_costs_hash: str
    zero_objective: float
    surrogate_trial_objective: float
    surrogate_objective_delta: float
    selected_increment_delta: float
    continuous_reconstruction_linear_delta: float | None
    continuous_terminal_linear_delta: float | None
    projected_reconstruction_linear_delta: float | None
    projected_terminal_linear_delta: float | None
    mgda_reason: str
    mgda_lambda: float
    mgda_direction_hash: str
    mgda_combined_gradient_hash: str
    code_coordinate_count: int
    scale_coordinate_count: int
    statistics_reduction_contract: str
    routing_statistics_hash: str | None
    routable: bool
    reject_reason: str | None
    certificate_hash: str


def _canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def route_certificate_hash(certificate: BicardinalityRouteCertificate) -> str:
    payload = dataclasses.asdict(certificate)
    payload.pop("certificate_hash")
    return _canonical_hash(payload)


def validate_route_scalar_contract(certificate: BicardinalityRouteCertificate) -> None:
    """Reject self-consistent hashes whose routing scalars contradict each other."""

    scalars = {
        "zero_objective": certificate.zero_objective,
        "surrogate_trial_objective": certificate.surrogate_trial_objective,
        "surrogate_objective_delta": certificate.surrogate_objective_delta,
        "selected_increment_delta": certificate.selected_increment_delta,
    }
    for scalar_name, scalar_value in scalars.items():
        if not math.isfinite(scalar_value):
            raise ValueError(f"route certificate {scalar_name} must be finite")
    optional_scalars = {
        "continuous_reconstruction_linear_delta": certificate.continuous_reconstruction_linear_delta,
        "continuous_terminal_linear_delta": certificate.continuous_terminal_linear_delta,
        "projected_reconstruction_linear_delta": certificate.projected_reconstruction_linear_delta,
        "projected_terminal_linear_delta": certificate.projected_terminal_linear_delta,
    }
    for optional_name, optional_value in optional_scalars.items():
        if optional_value is not None and not math.isfinite(optional_value):
            raise ValueError(f"route certificate {optional_name} must be finite when present")

    expected_delta = certificate.surrogate_trial_objective - certificate.zero_objective
    tolerance = 2e-6 * max(
        abs(certificate.zero_objective),
        abs(certificate.surrogate_trial_objective),
        abs(certificate.surrogate_objective_delta),
        abs(certificate.selected_increment_delta),
        1.0,
    )
    if not math.isclose(
        certificate.surrogate_objective_delta,
        expected_delta,
        rel_tol=2e-6,
        abs_tol=tolerance,
    ):
        raise ValueError("route certificate objective delta disagrees with trial minus zero objective")
    if not math.isclose(
        certificate.selected_increment_delta,
        certificate.surrogate_objective_delta,
        rel_tol=2e-6,
        abs_tol=tolerance,
    ):
        raise ValueError("route certificate selected increment delta disagrees with objective delta")

    expected_routable = certificate.surrogate_trial_objective < certificate.zero_objective
    if (certificate.surrogate_objective_delta < 0) is not expected_routable:
        raise ValueError("route certificate objective delta sign disagrees with trial improvement")
    if certificate.routable is not expected_routable:
        raise ValueError("route certificate routable flag disagrees with objective")
    expected_reason = None if expected_routable else "surrogate_objective_not_improved"
    if certificate.reject_reason != expected_reason:
        raise ValueError("route certificate reject reason disagrees with objective")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def validate_route_selection_contract(certificate: BicardinalityRouteCertificate) -> None:
    """Validate all state-independent fields used by global route selection."""

    validate_route_scalar_contract(certificate)
    if not certificate.module_name:
        raise ValueError("route certificate module name must be non-empty")
    if certificate.code_coordinate_count < 0 or certificate.scale_coordinate_count < 0:
        raise ValueError("route certificate coordinate counts must be non-negative")
    if not certificate.statistics_reduction_contract:
        raise ValueError("route certificate statistics reduction contract must be non-empty")
    if certificate.statistics_reduction_contract == DIRECT_STATISTICS_CONTRACT:
        if certificate.routing_statistics_hash is not None:
            raise ValueError("direct route certificate must not claim a streaming statistics hash")
    else:
        if certificate.routing_statistics_hash is None or not _is_sha256(certificate.routing_statistics_hash):
            raise ValueError("non-direct route certificate must bind a canonical statistics hash")
    expected_code_budget = min(
        certificate.limits.max_code_flips,
        int(math.floor(certificate.limits.max_flip_fraction * certificate.code_coordinate_count)),
    )
    expected_scale_budget = min(
        certificate.limits.max_scale_groups,
        int(math.floor(certificate.limits.max_scale_fraction * certificate.scale_coordinate_count)),
    )
    if certificate.code_budget != expected_code_budget or certificate.scale_budget != expected_scale_budget:
        raise ValueError("route certificate realized budgets disagree with limits and geometry")

    code_indices = certificate.selected_code_indices
    scale_indices = certificate.selected_scale_group_indices
    if code_indices != tuple(sorted(set(code_indices))):
        raise ValueError("route certificate code indices must be unique and strictly increasing")
    if scale_indices != tuple(sorted(set(scale_indices))):
        raise ValueError("route certificate scale indices must be unique and strictly increasing")
    if len(code_indices) != len(certificate.selected_code_directions):
        raise ValueError("route certificate selected code metadata lengths differ")
    if any(index < 0 or index >= certificate.code_coordinate_count for index in code_indices):
        raise ValueError("route certificate code index is out of range")
    if any(direction not in (-1, 1) for direction in certificate.selected_code_directions):
        raise ValueError("route certificate code direction must be -1 or +1")
    if len(scale_indices) != len(certificate.selected_scale_log_steps):
        raise ValueError("route certificate selected scale log-step metadata lengths differ")
    if len(scale_indices) != len(certificate.selected_scale_storage_values):
        raise ValueError("route certificate selected scale storage metadata lengths differ")
    if any(index < 0 or index >= certificate.scale_coordinate_count for index in scale_indices):
        raise ValueError("route certificate scale index is out of range")
    if any(not math.isfinite(value) for value in certificate.selected_scale_log_steps):
        raise ValueError("route certificate scale log steps must be finite")
    if any(not math.isfinite(value) or value == 0 for value in certificate.selected_scale_storage_values):
        raise ValueError("route certificate scale storage values must be finite and nonzero")
    if not certificate.selected_scale_storage_dtype:
        raise ValueError("route certificate scale storage dtype must be non-empty")
    if len(code_indices) > certificate.code_budget or len(scale_indices) > certificate.scale_budget:
        raise ValueError("route certificate support exceeds its realized budget")
    if certificate.touched_code_budget_boundary is not (len(code_indices) == certificate.code_budget and certificate.code_budget > 0):
        raise ValueError("route certificate code budget-boundary flag is inconsistent")
    if certificate.touched_scale_budget_boundary is not (
        len(scale_indices) == certificate.scale_budget and certificate.scale_budget > 0
    ):
        raise ValueError("route certificate scale budget-boundary flag is inconsistent")

    linear_deltas = (
        certificate.continuous_reconstruction_linear_delta,
        certificate.continuous_terminal_linear_delta,
        certificate.projected_reconstruction_linear_delta,
        certificate.projected_terminal_linear_delta,
    )
    if any(value is None for value in linear_deltas) and not all(value is None for value in linear_deltas):
        raise ValueError("route certificate linear deltas must be all present or all absent")
    if not math.isfinite(certificate.mgda_lambda) or not (0.0 <= certificate.mgda_lambda <= 1.0):
        raise ValueError("route certificate MGDA lambda must be finite and in [0, 1]")
    for name, value in {
        "source_current_hash": certificate.source_current_hash,
        "anchor_spec_hash": certificate.anchor_spec_hash,
        "target_step_hash": certificate.target_step_hash,
        "projected_qparam_step_hash": certificate.projected_qparam_step_hash,
        "realized_scale_step_hash": certificate.realized_scale_step_hash,
        "scale_costs_hash": certificate.scale_costs_hash,
        "mgda_direction_hash": certificate.mgda_direction_hash,
        "mgda_combined_gradient_hash": certificate.mgda_combined_gradient_hash,
    }.items():
        if not _is_sha256(value):
            raise ValueError(f"route certificate {name} is not a canonical SHA-256")


def _candidate_scale_steps(
    state: SliceState,
    target_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    candidate = (state.current.scales.float() * torch.exp(target_scale.float())).to(
        dtype=state.anchor_spec.scales.dtype
    )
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


def _linear_delta(gradient: torch.Tensor | None, step: torch.Tensor) -> float | None:
    if gradient is None:
        return None
    if gradient.shape != step.shape:
        raise ValueError("qparam gradient and analytic step must have identical shapes")
    if not torch.isfinite(gradient.float()).all():
        raise ValueError("qparam gradients must be finite")
    return float(torch.sum(gradient.float() * step.float()).item())


def route_bicardinality_supports(
    *,
    module_name: str,
    state: SliceState,
    mgda: MGDAResult,
    metric: ArrowheadPullbackMetric,
    limits: RoutingLimits,
    reconstruction_qparam_grad: torch.Tensor | None = None,
    terminal_qparam_grad: torch.Tensor | None = None,
    statistics_reduction_contract: str = DIRECT_STATISTICS_CONTRACT,
    routing_statistics_hash: str | None = None,
) -> BicardinalityRouteCertificate:
    """Return the exact V10 support choice without constructing hard weights."""

    if not module_name:
        raise ValueError("module_name must be non-empty")
    if not (mgda.accepted and mgda.common_descent):
        raise ValueError("routing requires accepted common-descent MGDA")
    if (reconstruction_qparam_grad is None) != (terminal_qparam_grad is None):
        raise ValueError("both qparam gradients must be provided together")
    if not statistics_reduction_contract:
        raise ValueError("statistics_reduction_contract must be non-empty")
    if statistics_reduction_contract == DIRECT_STATISTICS_CONTRACT:
        if routing_statistics_hash is not None:
            raise ValueError("direct routing must not claim a streaming statistics hash")
    elif routing_statistics_hash is None or not _is_sha256(routing_statistics_hash):
        raise ValueError("non-direct routing requires a canonical statistics hash")
    state.assert_anchor_unchanged()
    if metric.codes_shape != tuple(state.anchor_spec.codes.shape):
        raise ValueError("metric code geometry does not match the quantized module")
    if metric.scales_shape != tuple(state.anchor_spec.scales.shape):
        raise ValueError("metric scale geometry does not match the quantized module")

    target_step = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=limits.scale_alpha,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
    )
    target_code, target_scale = metric.split(target_step)
    candidate_scales, realized_all = _candidate_scale_steps(state, target_scale)

    grouped_target_code = target_code.reshape_as(metric.c)
    cross_sum = torch.sum(metric.c.float() * grouped_target_code.float(), dim=2)
    scale_costs = (
        0.5 * metric.a.float() * realized_all.square()
        - metric.a.float() * realized_all * target_scale
        - realized_all * cross_sum
    )
    scale_count = int(state.anchor_spec.scales.numel())
    scale_budget = min(limits.max_scale_groups, int(math.floor(limits.max_scale_fraction * scale_count)))
    flat_scale_costs = scale_costs.reshape(-1)
    scale_ranked_by_cost = torch.argsort(flat_scale_costs, stable=True)
    scale_ranked_by_cost = scale_ranked_by_cost[flat_scale_costs[scale_ranked_by_cost] < 0][:scale_budget]

    sparse_scale_step = torch.zeros_like(realized_all)
    sparse_scale_step.reshape(-1)[scale_ranked_by_cost] = realized_all.reshape(-1)[scale_ranked_by_cost]

    code_count = int(state.anchor_spec.codes.numel())
    code_budget = min(limits.max_code_flips, int(math.floor(limits.max_flip_fraction * code_count)))
    current_codes = state.current.codes.long().reshape(-1)
    d_flat = metric.d.reshape(-1).float()
    c_flat = metric.c.reshape(-1).float()
    target_code_flat = target_code.reshape(-1).float()
    scale_residual = (sparse_scale_step - target_scale).unsqueeze(-1).expand_as(metric.c).reshape(-1).float()
    legal_plus = current_codes < state.anchor_spec.qmax
    legal_minus = current_codes > state.anchor_spec.qmin
    best_increment = torch.zeros_like(target_code_flat)
    best_event = torch.zeros_like(current_codes)
    for event_value, legal_mask in ((-1, legal_minus), (1, legal_plus)):
        event = torch.full_like(target_code_flat, float(event_value))
        increment = 0.5 * d_flat * (event.square() - 2.0 * event * target_code_flat) + c_flat * event * scale_residual
        take = legal_mask & (increment < best_increment)
        best_increment = torch.where(take, increment, best_increment)
        best_event = torch.where(take, torch.full_like(best_event, event_value), best_event)
    code_ranked_by_cost = torch.argsort(best_increment, stable=True)
    code_ranked_by_cost = code_ranked_by_cost[best_increment[code_ranked_by_cost] < 0][:code_budget]

    code_step = torch.zeros_like(state.current.codes, dtype=torch.float32)
    code_step.reshape(-1)[code_ranked_by_cost] = best_event[code_ranked_by_cost].float()
    projected_step = metric.join(code_step.reshape_as(metric.d), sparse_scale_step)
    zero_objective = arrowhead_quadratic_objective(metric, torch.zeros_like(target_step), target_step)
    trial_objective = arrowhead_quadratic_objective(metric, projected_step, target_step)
    objective_delta = float(trial_objective - zero_objective)
    selected_increment_delta = float(
        flat_scale_costs[scale_ranked_by_cost].sum().item() + best_increment[code_ranked_by_cost].sum().item()
    )
    tolerance = 2e-6 * max(abs(objective_delta), abs(selected_increment_delta), abs(zero_objective), 1.0)
    if not math.isclose(objective_delta, selected_increment_delta, rel_tol=2e-6, abs_tol=tolerance):
        raise RuntimeError(
            "selected coordinate increments do not reproduce the full arrowhead objective delta: "
            f"objective={objective_delta}, increments={selected_increment_delta}"
        )

    continuous_reconstruction = _linear_delta(reconstruction_qparam_grad, target_step)
    continuous_terminal = _linear_delta(terminal_qparam_grad, target_step)
    projected_reconstruction = _linear_delta(reconstruction_qparam_grad, projected_step)
    projected_terminal = _linear_delta(terminal_qparam_grad, projected_step)
    routable = bool(trial_objective < zero_objective)
    reject_reason = None if routable else "surrogate_objective_not_improved"

    code_ranked = torch.sort(code_ranked_by_cost).values
    scale_ranked = torch.sort(scale_ranked_by_cost).values
    selected_code_indices = tuple(int(value) for value in code_ranked.tolist())
    selected_code_directions = tuple(int(value) for value in best_event[code_ranked].long().tolist())
    selected_scale_indices = tuple(int(value) for value in scale_ranked.tolist())
    selected_scale_log_steps = tuple(float(realized_all.reshape(-1)[index].item()) for index in selected_scale_indices)
    selected_scale_storage_values = tuple(
        float(candidate_scales.reshape(-1)[index].item()) for index in selected_scale_indices
    )

    unsigned = BicardinalityRouteCertificate(
        router_version=ROUTER_VERSION,
        module_name=module_name,
        source_current_hash=state.current_hash(),
        anchor_spec_hash=state.anchor_spec.spec_hash(),
        limits=limits,
        code_budget=code_budget,
        scale_budget=scale_budget,
        selected_code_indices=selected_code_indices,
        selected_code_directions=selected_code_directions,
        selected_scale_group_indices=selected_scale_indices,
        selected_scale_log_steps=selected_scale_log_steps,
        selected_scale_storage_values=selected_scale_storage_values,
        selected_scale_storage_dtype=str(candidate_scales.dtype),
        touched_code_budget_boundary=bool(len(selected_code_indices) == code_budget and code_budget > 0),
        touched_scale_budget_boundary=bool(len(selected_scale_indices) == scale_budget and scale_budget > 0),
        target_step_hash=tensor_sha256(target_step),
        projected_qparam_step_hash=tensor_sha256(projected_step),
        realized_scale_step_hash=tensor_sha256(sparse_scale_step),
        scale_costs_hash=tensor_sha256(scale_costs),
        zero_objective=float(zero_objective),
        surrogate_trial_objective=float(trial_objective),
        surrogate_objective_delta=objective_delta,
        selected_increment_delta=selected_increment_delta,
        continuous_reconstruction_linear_delta=continuous_reconstruction,
        continuous_terminal_linear_delta=continuous_terminal,
        projected_reconstruction_linear_delta=projected_reconstruction,
        projected_terminal_linear_delta=projected_terminal,
        mgda_reason=mgda.reason,
        mgda_lambda=float(mgda.lambd),
        mgda_direction_hash=tensor_sha256(mgda.direction),
        mgda_combined_gradient_hash=tensor_sha256(mgda.combined_gradient),
        code_coordinate_count=code_count,
        scale_coordinate_count=scale_count,
        statistics_reduction_contract=statistics_reduction_contract,
        routing_statistics_hash=routing_statistics_hash,
        routable=routable,
        reject_reason=reject_reason,
        certificate_hash="",
    )
    return dataclasses.replace(unsigned, certificate_hash=route_certificate_hash(unsigned))


def route_pcqr_v11_module(
    *,
    module_name: str,
    state: SliceState,
    x: torch.Tensor,
    y_float: torch.Tensor,
    terminal_weight_grad: torch.Tensor,
    limits: RoutingLimits,
    damping: float,
    abs_norm_eps: float = 1e-12,
    rel_norm_eps: float = 0.0,
) -> BicardinalityRouteCertificate:
    """Build a V10.2-equivalent analytic route directly from module signals."""

    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=damping)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = scale_invariant_two_objective_mgda_metric(
        g_r,
        g_t,
        metric,
        abs_norm_eps=abs_norm_eps,
        rel_norm_eps=rel_norm_eps,
    )
    if not mgda.accepted:
        raise ValueError(f"scale-invariant MGDA did not produce common descent: {mgda.reason}")
    return route_bicardinality_supports(
        module_name=module_name,
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
        reconstruction_qparam_grad=g_r,
        terminal_qparam_grad=g_t,
    )


def reconstruct_projected_qparam_step(
    state: SliceState,
    certificate: BicardinalityRouteCertificate,
) -> torch.Tensor:
    """Reconstruct the sparse analytic step without retaining dense router state."""

    if state.current_hash() != certificate.source_current_hash:
        raise ValueError("route certificate source current hash mismatch")
    code = torch.zeros_like(state.current.codes, dtype=torch.float32)
    scale = torch.zeros_like(state.current.scales, dtype=torch.float32)
    if len(certificate.selected_code_indices) != len(certificate.selected_code_directions):
        raise ValueError("selected code metadata lengths differ")
    if len(certificate.selected_scale_group_indices) != len(certificate.selected_scale_log_steps):
        raise ValueError("selected scale metadata lengths differ")
    for index, direction in zip(certificate.selected_code_indices, certificate.selected_code_directions, strict=True):
        if not (0 <= index < code.numel()) or direction not in (-1, 1):
            raise ValueError("selected code metadata is out of range")
        code.reshape(-1)[index] = float(direction)
    for index, step in zip(certificate.selected_scale_group_indices, certificate.selected_scale_log_steps, strict=True):
        if not (0 <= index < scale.numel()) or not math.isfinite(step):
            raise ValueError("selected scale metadata is out of range")
        scale.reshape(-1)[index] = float(step)
    return torch.cat([code.reshape(-1), scale.reshape(-1)])


def validate_route_certificate(state: SliceState, certificate: BicardinalityRouteCertificate) -> None:
    if certificate.router_version != ROUTER_VERSION:
        raise ValueError("route certificate version mismatch")
    if state.anchor_spec.spec_hash() != certificate.anchor_spec_hash:
        raise ValueError("route certificate anchor spec hash mismatch")
    if certificate.certificate_hash != route_certificate_hash(certificate):
        raise ValueError("route certificate hash mismatch")
    validate_route_selection_contract(certificate)
    if certificate.code_coordinate_count != state.current.codes.numel():
        raise ValueError("route certificate code geometry disagrees with current state")
    if certificate.scale_coordinate_count != state.current.scales.numel():
        raise ValueError("route certificate scale geometry disagrees with current state")
    if certificate.selected_scale_storage_dtype != str(state.current.scales.dtype):
        raise ValueError("route certificate scale storage dtype disagrees with current state")
    projected = reconstruct_projected_qparam_step(state, certificate)
    if tensor_sha256(projected) != certificate.projected_qparam_step_hash:
        raise ValueError("route certificate projected step hash mismatch")


def select_top_m_routes(
    routes: Sequence[BicardinalityRouteCertificate],
    *,
    top_m: int,
    require_projected_common_descent: bool = False,
) -> tuple[BicardinalityRouteCertificate, ...]:
    """Deterministically retain the most negative certified module routes."""

    if top_m < 0:
        raise ValueError("top_m must be non-negative")
    names = [route.module_name for route in routes]
    if any(not name for name in names):
        raise ValueError("module route names must be non-empty")
    if len(set(names)) != len(names):
        raise ValueError("module route names must be unique")
    eligible = []
    for route in routes:
        if route.certificate_hash != route_certificate_hash(route):
            raise ValueError(f"route certificate hash mismatch: {route.module_name}")
        validate_route_selection_contract(route)
        if not route.routable or route.surrogate_objective_delta >= 0:
            continue
        if require_projected_common_descent:
            if route.projected_reconstruction_linear_delta is None or route.projected_terminal_linear_delta is None:
                continue
            if route.projected_reconstruction_linear_delta > 0 or route.projected_terminal_linear_delta > 0:
                continue
        eligible.append(route)
    eligible.sort(
        key=lambda route: (
            route.surrogate_objective_delta,
            route.module_name,
            route.source_current_hash,
            route.certificate_hash,
        )
    )
    return tuple(eligible[:top_m])
