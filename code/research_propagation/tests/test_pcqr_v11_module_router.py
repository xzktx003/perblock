from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    build_bicardinality_hard_proposal,
    build_pcqr_v102_pipeline_trial,
    qparam_step_from_current_to_trial,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import (
    BicardinalityRouteCertificate,
    RoutingLimits,
    reconstruct_projected_qparam_step,
    route_bicardinality_supports,
    route_certificate_hash,
    route_pcqr_v11_module,
    select_top_m_routes,
    validate_route_certificate,
)
from research_propagation.pcqr_v103_canonical_support import canonicalize_trial_support_order


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state(*, dtype: torch.dtype = torch.float32, signed: bool = False) -> SliceState:
    scales = torch.tensor([[-1.0, 2.0]], dtype=dtype) if signed else torch.ones((1, 2), dtype=dtype)
    anchor = AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
        scales=scales,
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float16 if dtype is torch.float16 else torch.float32,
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


def _mgda(state: SliceState, direction: torch.Tensor) -> MGDAResult:
    return MGDAResult(
        accepted=True,
        reason="test_common_descent",
        lambd=0.5,
        direction=direction.float(),
        combined_gradient=-direction.float(),
        g_r_dot_d=-1.0,
        g_t_dot_d=-1.0,
        denominator=1.0,
        kkt_stationarity=0.0,
        kkt_checked=True,
        common_descent=True,
    )


def _limits(**updates) -> RoutingLimits:
    values = {
        "max_code_flips": 1,
        "max_flip_fraction": 1.0,
        "max_scale_groups": 1,
        "max_scale_fraction": 1.0,
        "max_abs_log_scale_step": 1.0,
        "scale_alpha": 1.0,
    }
    values.update(updates)
    return RoutingLimits(**values)


def test_router_matches_v10_builder_supports_and_objective_without_dense_retention() -> None:
    state = _state()
    metric = _metric()
    mgda = _mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2]))
    limits = _limits()
    route = route_bicardinality_supports(
        module_name="layer.0.proj",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    trial = build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=limits.max_code_flips,
        max_flip_fraction=limits.max_flip_fraction,
        max_scale_groups=limits.max_scale_groups,
        max_scale_fraction=limits.max_scale_fraction,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
        scale_alpha=limits.scale_alpha,
        continuous_terminal_delta=-1.0,
    )
    projected = reconstruct_projected_qparam_step(state, route)
    assert route.routable is True
    assert route.selected_code_indices == trial.selected_code_indices
    assert route.selected_code_directions == trial.selected_code_directions
    assert route.selected_scale_group_indices == trial.selected_scale_group_indices
    assert torch.equal(projected, trial.qparam_direction)
    assert route.projected_qparam_step_hash == tensor_sha256(trial.qparam_direction)
    assert route.target_step_hash == tensor_sha256(trial.continuous_target_step)
    assert route.zero_objective == pytest.approx(trial.zero_objective)
    assert route.surrogate_trial_objective == pytest.approx(trial.trial_objective)
    assert route.surrogate_objective_delta == pytest.approx(route.selected_increment_delta)
    assert not any(isinstance(value, torch.Tensor) for value in dataclasses.asdict(route).values())
    validate_route_certificate(state, route)


def test_router_nonimprovement_matches_v10_fallback() -> None:
    state = _state()
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    mgda = _mgda(state, torch.zeros(6))
    limits = _limits(max_code_flips=0, max_scale_groups=0)
    route = route_bicardinality_supports(
        module_name="layer.zero",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    trial = build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=0,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=0.0,
    )
    assert route.routable is False
    assert route.reject_reason == "surrogate_objective_not_improved"
    assert route.surrogate_objective_delta == pytest.approx(0.0)
    assert trial.is_fallback is True


def test_signed_fp16_scale_cast_and_cap_match_v10() -> None:
    state = _state(dtype=torch.float16, signed=True)
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    mgda = _mgda(state, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4, -0.3]))
    limits = _limits(max_code_flips=0, max_scale_groups=2, max_abs_log_scale_step=0.25)
    route = route_bicardinality_supports(
        module_name="layer.signed",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    trial = canonicalize_trial_support_order(
        state,
        build_bicardinality_hard_proposal(
            state,
            mgda,
            metric=metric,
            max_code_flips=0,
            max_flip_fraction=1.0,
            max_scale_groups=2,
            max_scale_fraction=1.0,
            max_abs_log_scale_step=0.25,
            scale_alpha=1.0,
            continuous_terminal_delta=-1.0,
        ),
    )
    assert route.selected_scale_storage_dtype == "torch.float16"
    assert route.selected_scale_group_indices == trial.selected_scale_group_indices
    selected = tuple(float(trial.materialized.scales.reshape(-1)[index]) for index in route.selected_scale_group_indices)
    assert route.selected_scale_storage_values == selected
    assert route.projected_qparam_step_hash == tensor_sha256(trial.qparam_direction)


def test_scale_and_code_ties_are_stable_by_flat_index() -> None:
    state = _state()
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    route = route_bicardinality_supports(
        module_name="layer.ties",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 1.2, 0.0, 0.0, 0.3, 0.3])),
        metric=metric,
        limits=_limits(),
    )
    assert route.selected_code_indices == (0,)
    assert route.selected_scale_group_indices == (0,)


def test_router_writes_multisupport_metadata_in_v103_canonical_order() -> None:
    state = _state()
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    mgda = _mgda(state, torch.tensor([0.6, 1.2, 0.8, 1.5, 0.2, 0.4]))
    limits = _limits(max_code_flips=3, max_scale_groups=2)
    route = route_bicardinality_supports(
        module_name="layer.multi",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    )
    original = build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=3,
        max_flip_fraction=1.0,
        max_scale_groups=2,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    fixed = canonicalize_trial_support_order(state, original)
    assert route.selected_code_indices == fixed.selected_code_indices == (1, 2, 3)
    assert route.selected_code_directions == fixed.selected_code_directions
    assert route.selected_scale_group_indices == fixed.selected_scale_group_indices == (0, 1)
    assert route.projected_qparam_step_hash == tensor_sha256(fixed.qparam_direction)
    assert route.surrogate_trial_objective == pytest.approx(fixed.trial_objective)


def test_pipeline_route_matches_v102_builder_and_exposes_linear_deltas() -> None:
    state = _state()
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.2], [0.1], [0.0]])
    terminal_weight_grad = torch.tensor([[0.0, -1.0, 0.0, 0.0]])
    limits = _limits(max_abs_log_scale_step=0.01)
    route = route_pcqr_v11_module(
        module_name="layer.pipeline",
        state=state,
        x=x,
        y_float=y_float,
        terminal_weight_grad=terminal_weight_grad,
        limits=limits,
        damping=0.25,
    )
    trial = build_pcqr_v102_pipeline_trial(
        state,
        x=x,
        y_float=y_float,
        terminal_weight_grad=terminal_weight_grad,
        max_code_flips=limits.max_code_flips,
        max_flip_fraction=limits.max_flip_fraction,
        max_scale_groups=limits.max_scale_groups,
        max_scale_fraction=limits.max_scale_fraction,
        max_abs_log_scale_step=limits.max_abs_log_scale_step,
        scale_alpha=limits.scale_alpha,
        damping=0.25,
    )
    assert route.selected_code_indices == trial.selected_code_indices
    assert route.selected_scale_group_indices == trial.selected_scale_group_indices
    assert route.projected_qparam_step_hash == tensor_sha256(qparam_step_from_current_to_trial(state.anchor_spec, state.current, trial.materialized))
    assert route.continuous_reconstruction_linear_delta is not None
    assert route.continuous_terminal_linear_delta == pytest.approx(trial.continuous_terminal_delta)
    assert route.projected_reconstruction_linear_delta is not None
    assert route.projected_terminal_linear_delta is not None


def test_top_m_selection_is_deterministic_and_can_require_projected_common_descent() -> None:
    state = _state()
    metric = _metric()
    base = route_bicardinality_supports(
        module_name="z",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])),
        metric=metric,
        limits=_limits(),
        reconstruction_qparam_grad=torch.full((6,), -1.0),
        terminal_qparam_grad=torch.full((6,), -1.0),
    )
    alpha = dataclasses.replace(base, module_name="a", certificate_hash="")
    alpha = dataclasses.replace(alpha, certificate_hash=route_certificate_hash(alpha))
    rejected = dataclasses.replace(
        base,
        module_name="bad",
        routable=False,
        reject_reason="surrogate_objective_not_improved",
        surrogate_trial_objective=base.zero_objective,
        surrogate_objective_delta=0.0,
        selected_increment_delta=0.0,
        certificate_hash="",
    )
    rejected = dataclasses.replace(rejected, certificate_hash=route_certificate_hash(rejected))
    selected = select_top_m_routes([base, rejected, alpha], top_m=1)
    assert tuple(route.module_name for route in selected) == ("a",)
    selected_common = select_top_m_routes([base, alpha], top_m=2, require_projected_common_descent=True)
    assert tuple(route.module_name for route in selected_common) == ("a", "z")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"max_code_flips": -1}, "non-negative"),
        ({"max_flip_fraction": 1.1}, r"in \[0, 1\]"),
        ({"max_scale_groups": -1}, "non-negative"),
        ({"max_scale_fraction": float("nan")}, "finite"),
        ({"max_abs_log_scale_step": -0.1}, "non-negative"),
        ({"scale_alpha": float("inf")}, "finite"),
    ],
)
def test_invalid_routing_limits_are_rejected(kwargs, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _limits(**kwargs)


def test_router_rejects_noncommon_mgda_and_mismatched_gradients() -> None:
    state = _state()
    mgda = dataclasses.replace(_mgda(state, torch.ones(6)), accepted=False, common_descent=False)
    with pytest.raises(ValueError, match="common-descent"):
        route_bicardinality_supports(
            module_name="bad",
            state=state,
            mgda=mgda,
            metric=_metric(),
            limits=_limits(),
        )
    with pytest.raises(ValueError, match="provided together"):
        route_bicardinality_supports(
            module_name="bad",
            state=state,
            mgda=_mgda(state, torch.ones(6)),
            metric=_metric(),
            limits=_limits(),
            reconstruction_qparam_grad=torch.ones(6),
        )


def test_certificate_detects_sparse_metadata_and_hash_tamper() -> None:
    state = _state()
    route = route_bicardinality_supports(
        module_name="layer.cert",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])),
        metric=_metric(),
        limits=_limits(),
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_route_certificate(state, dataclasses.replace(route, selected_code_directions=(-1,)))
    with pytest.raises(ValueError, match="source current"):
        reconstruct_projected_qparam_step(_state(), dataclasses.replace(route, source_current_hash="0" * 64))


def test_router_source_has_no_hard_builder_dependency() -> None:
    source = (Path(__file__).resolve().parents[1] / "pcqr_v11_module_router.py").read_text(encoding="utf-8")
    forbidden = (
        "materialize_" + "w3_slice_from_storage",
        "_candidate_" + "signed_scales",
        "_TRIAL_" + "BUILDER_TOKEN",
        "Proximal" + "Trial",
    )
    for name in forbidden:
        assert name not in source


def test_top_m_rejects_duplicate_names_and_tampered_certificate() -> None:
    state = _state()
    route = route_bicardinality_supports(
        module_name="dup",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])),
        metric=_metric(),
        limits=_limits(),
    )
    with pytest.raises(ValueError, match="unique"):
        select_top_m_routes([route, route], top_m=1)
    with pytest.raises(ValueError, match="hash mismatch"):
        select_top_m_routes([dataclasses.replace(route, surrogate_objective_delta=-999.0)], top_m=1)
    with pytest.raises(ValueError, match="non-negative"):
        select_top_m_routes([route], top_m=-1)


def test_rehashed_scalar_inconsistency_is_rejected_by_validator_and_selector() -> None:
    state = _state()
    route = route_bicardinality_supports(
        module_name="scalar.forger",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])),
        metric=_metric(),
        limits=_limits(),
    )
    forged = dataclasses.replace(
        route,
        zero_objective=0.0,
        surrogate_trial_objective=1.0,
        surrogate_objective_delta=-1.0,
        selected_increment_delta=-1.0,
        routable=True,
        reject_reason=None,
        certificate_hash="",
    )
    forged = dataclasses.replace(forged, certificate_hash=route_certificate_hash(forged))

    with pytest.raises(ValueError, match="delta disagrees"):
        validate_route_certificate(state, forged)
    with pytest.raises(ValueError, match="delta disagrees"):
        select_top_m_routes([forged], top_m=1)


def test_rehashed_nonfinite_projected_delta_is_rejected_before_common_descent_selection() -> None:
    state = _state()
    route = route_bicardinality_supports(
        module_name="nan.forger",
        state=state,
        mgda=_mgda(state, torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])),
        metric=_metric(),
        limits=_limits(),
        reconstruction_qparam_grad=torch.full((6,), -1.0),
        terminal_qparam_grad=torch.full((6,), -1.0),
    )
    forged = dataclasses.replace(route, projected_reconstruction_linear_delta=float("nan"), certificate_hash="")

    with pytest.raises(ValueError, match="Out of range"):
        route_certificate_hash(forged)
    with pytest.raises(ValueError, match="Out of range"):
        select_top_m_routes([forged], top_m=1, require_projected_common_descent=True)
