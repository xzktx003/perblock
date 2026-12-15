from __future__ import annotations

import dataclasses
import random

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    arrowhead_quadratic_objective,
    bicardinality_clipped_target_step,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import RoutingLimits, route_bicardinality_supports  # type: ignore[import-untyped]
from research_propagation.pcqr_v16_v11_adapter import (  # type: ignore[import-untyped]
    _best_legal_event,
    adapter_certificate_hash,
    construct_v16_groups_from_v11,
    reconstruct_v16_v11_qparam_step,
    solve_v11_with_v16_joint_projection,
    validate_v16_v11_adapter_certificate,
)


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state(*, codes: torch.Tensor | None = None, scales: torch.Tensor | None = None) -> SliceState:
    code_tensor = torch.tensor([[3, 3, 3, 3]], dtype=torch.int64) if codes is None else codes
    scale_tensor = torch.ones((1, 2), dtype=torch.float32) if scales is None else scales
    anchor = AnchorW3(
        codes=code_tensor,
        scales=scale_tensor,
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float16 if scale_tensor.dtype is torch.float16 else torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone(current))


def _limits(**updates: object) -> RoutingLimits:
    values: dict[str, object] = {
        "max_code_flips": 1,
        "max_flip_fraction": 1.0,
        "max_scale_groups": 1,
        "max_scale_fraction": 1.0,
        "max_abs_log_scale_step": 1.0,
        "scale_alpha": 1.0,
    }
    values.update(updates)
    return RoutingLimits(**values)  # type: ignore[arg-type]


def _mgda(direction: torch.Tensor) -> MGDAResult:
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


def _metric(*, cross: torch.Tensor | None = None) -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.zeros(1, 2, 2) if cross is None else cross,
        a=torch.ones(1, 2),
        group_size=2,
    )


def test_local_cost_decomposition_matches_full_arrowhead_for_off_and_on() -> None:
    state = _state()
    metric = _metric(cross=torch.tensor([[[0.25, -0.10], [0.0, 0.0]]]))
    mgda = _mgda(torch.tensor([1.4, 0.3, 0.0, 0.0, 0.2, 0.0]))
    groups, target_step, metadata = construct_v16_groups_from_v11(
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(max_code_flips=2, max_scale_groups=1),
    )
    group = groups[0]
    assert group.off_events and group.on_events
    zero = arrowhead_quadratic_objective(metric, torch.zeros_like(target_step), target_step)
    scale_index = metadata[0].scale_group_index
    for scale_state, scale_cost, event in (
        (0, 0.0, group.off_events[0]),
        (1, group.scale_activation_cost, group.on_events[0]),
    ):
        code = torch.zeros_like(state.current.codes, dtype=torch.float32).reshape(-1)
        scale = torch.zeros_like(state.current.scales, dtype=torch.float32).reshape(-1)
        code[event.code_index] = float(event.direction)
        if scale_state:
            scale[scale_index] = metadata[0].realized_log_step
        step = torch.cat([code, scale])
        full_delta = arrowhead_quadratic_objective(metric, step, target_step) - zero
        assert full_delta == pytest.approx(scale_cost + event.cost, rel=2e-6, abs=2e-6)


def test_w3_boundaries_allow_only_legal_direction_and_prune_nonnegative() -> None:
    state = _state(codes=torch.tensor([[0, 7, 3, 3]], dtype=torch.int64))
    metric = _metric()
    mgda = _mgda(torch.tensor([2.0, -2.0, 0.05, 0.05, 0.0, 0.0]))
    groups, _, _ = construct_v16_groups_from_v11(
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(max_code_flips=4, max_scale_groups=0),
    )
    events = {event.code_index: event for event in groups[0].off_events}
    assert events[0].direction == 1
    assert events[1].direction == -1
    assert 2 not in events
    assert 3 not in events


def test_joint_v16_projection_beats_v11_sequential_scale_first_when_synergy_exists() -> None:
    state = _state()
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [-0.9, 0.0]]]),
        a=torch.tensor([[1.0, 1.0]]),
        group_size=2,
    )
    mgda = _mgda(torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.2]))
    result = solve_v11_with_v16_joint_projection(
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(max_code_flips=1, max_scale_groups=1),
    )
    assert result.v16_certificate.incumbent.objective < 0.0
    assert result.certificate.surrogate_objective_delta < result.v16_certificate.incumbent.objective
    assert result.certificate.selected_code_indices == (2,)
    assert result.certificate.selected_scale_group_indices == (1,)
    v11_route = route_bicardinality_supports(
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(max_code_flips=1, max_scale_groups=1),
    )
    assert result.certificate.surrogate_objective_delta < v11_route.surrogate_objective_delta


def test_signed_fp16_cast_metadata_and_reconstructed_step_hash() -> None:
    state = _state(scales=torch.tensor([[-1.0, 2.0]], dtype=torch.float16))
    metric = _metric()
    mgda = _mgda(torch.tensor([0.0, 0.0, 0.0, 0.0, 0.3, -0.25]))
    result = solve_v11_with_v16_joint_projection(
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(max_code_flips=0, max_scale_groups=2, max_abs_log_scale_step=0.25),
    )
    assert result.certificate.selected_scale_storage_dtype == "torch.float16"
    assert result.certificate.selected_scale_group_indices == (0, 1)
    assert result.certificate.selected_scale_storage_values[0] < 0.0
    projected = reconstruct_v16_v11_qparam_step(state, dataclasses.asdict(result.certificate))
    assert tensor_sha256(projected) == result.certificate.projected_qparam_step_hash


def test_certificate_tamper_is_rejected_and_rebuild_matches() -> None:
    state = _state()
    metric = _metric()
    mgda = _mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0]))
    limits = _limits()
    result = solve_v11_with_v16_joint_projection(module_name="m", state=state, mgda=mgda, metric=metric, limits=limits)
    assert validate_v16_v11_adapter_certificate(
        dataclasses.asdict(result.certificate),
        module_name="m",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=limits,
    ) == result.certificate
    tampered = dataclasses.replace(result.certificate, selected_code_indices=(99,))
    tampered = dataclasses.replace(tampered, certificate_hash=adapter_certificate_hash(tampered))
    with pytest.raises(ValueError, match="differs from independent rebuild"):
        validate_v16_v11_adapter_certificate(
            tampered,
            module_name="m",
            state=state,
            mgda=mgda,
            metric=metric,
            limits=limits,
        )


def test_adapter_result_exposes_no_dense_hard_tensor_output() -> None:
    state = _state()
    result = solve_v11_with_v16_joint_projection(
        module_name="m",
        state=state,
        mgda=_mgda(torch.tensor([1.1, 0.0, 0.0, 0.0, 0.2, 0.0])),
        metric=_metric(),
        limits=_limits(),
    )
    payload = dataclasses.asdict(result.certificate)
    assert all(not isinstance(value, torch.Tensor) for value in payload.values())
    assert "hard_weight" not in repr(payload)


def test_v11_stable_minus_before_plus_tie_per_coordinate() -> None:
    state = _state()
    metric = _metric()
    groups, _, _ = construct_v16_groups_from_v11(
        module_name="m",
        state=state,
        mgda=_mgda(torch.zeros(6)),
        metric=metric,
        limits=_limits(max_code_flips=1, max_scale_groups=0),
    )
    # Zero target makes ±1 equally bad and nonnegative, so no event survives.
    assert groups[0].off_events == ()
    event = _best_legal_event(
        module_name="m",
        scale_group_index=0,
        scale_state=0,
        code_index=0,
        current_code=3,
        qmin=0,
        qmax=7,
        d_value=-1.0,
        c_value=0.0,
        target_code=0.0,
        scale_step=0.0,
        target_scale=0.0,
    )
    assert event is not None
    assert event.direction == -1


def test_padded_event_ids_preserve_v11_numeric_ties_above_single_digits() -> None:
    anchor = AnchorW3(
        codes=torch.full((1, 12), 3, dtype=torch.int64),
        scales=torch.ones((1, 12), dtype=torch.float32),
        qzeros=torch.full((1, 12), 3, dtype=torch.int64),
        group_size=1,
        deployment_dtype=torch.float32,
    )
    current = anchor.materialize_anchor()
    state = SliceState(anchor, current, _clone(current))
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 12, 1),
        c=torch.zeros(1, 12, 1),
        a=torch.ones(1, 12),
        group_size=1,
    )
    direction = torch.cat([torch.full((12,), 1.2), torch.full((12,), 0.2)])
    limits = _limits(max_code_flips=1, max_scale_groups=1)

    result = solve_v11_with_v16_joint_projection(
        module_name="m",
        state=state,
        mgda=_mgda(direction),
        metric=metric,
        limits=limits,
    )
    v11 = route_bicardinality_supports(
        module_name="m",
        state=state,
        mgda=_mgda(direction),
        metric=metric,
        limits=limits,
    )

    assert result.v16_certificate.incumbent.code_indices == v11.selected_code_indices == (0,)
    assert result.v16_certificate.incumbent.scale_group_ids == ("m:sg000000000000",)
    assert v11.selected_scale_group_indices == (0,)


def test_randomized_v16_incumbent_reproduces_v11_sequential_route() -> None:
    rng = random.Random(1616)
    state = _state(codes=torch.tensor([[0, 7, 3, 4]], dtype=torch.int64))
    for case_index in range(48):
        d = torch.tensor([rng.uniform(0.5, 2.0) for _ in range(4)], dtype=torch.float32).reshape(1, 2, 2)
        c = torch.tensor([rng.uniform(-0.2, 0.2) for _ in range(4)], dtype=torch.float32).reshape(1, 2, 2)
        a = torch.sum(c.square() / d, dim=2) + 0.5
        metric = ArrowheadPullbackMetric(d=d, c=c, a=a, group_size=2)
        direction = torch.tensor([rng.uniform(-2.0, 2.0) for _ in range(6)], dtype=torch.float32)
        limits = _limits(
            max_code_flips=case_index % 3,
            max_scale_groups=(case_index // 3) % 3,
            max_abs_log_scale_step=0.35,
        )
        mgda = _mgda(direction)

        result = solve_v11_with_v16_joint_projection(
            module_name=f"m{case_index}",
            state=state,
            mgda=mgda,
            metric=metric,
            limits=limits,
        )
        v11 = route_bicardinality_supports(
            module_name=f"m{case_index}",
            state=state,
            mgda=mgda,
            metric=metric,
            limits=limits,
        )

        assert result.v16_certificate.incumbent.objective == pytest.approx(
            v11.surrogate_objective_delta, rel=2e-6, abs=2e-6
        )
        assert result.v16_certificate.dp_optimum.objective <= result.v16_certificate.incumbent.objective + 1e-9
