from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (  # type: ignore[import-untyped]
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    SliceState,
    tensor_sha256,
)
from research_propagation.pcqr_v11_module_router import RoutingLimits, route_bicardinality_supports  # type: ignore[import-untyped]
from research_propagation.pcqr_v17_v11_fold_adapter import (  # type: ignore[import-untyped]
    adapter_certificate_hash,
    construct_v17_groups_from_v11_twofold,
    reconstruct_v17_v11_qparam_step,
    solve_v11_with_v17_twofold_projection,
    validate_v17_v11_fold_adapter_certificate,
)


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        materialized.codes.clone(),
        materialized.scales.clone(),
        materialized.qzeros.clone(),
        materialized.hard_weight.clone(),
        materialized.surrogate_weight.clone(),
    )


def _state(*, codes: torch.Tensor | None = None, scales: torch.Tensor | None = None, group_size: int = 2) -> SliceState:
    code_tensor = torch.tensor([[3, 3, 3, 3]], dtype=torch.int64) if codes is None else codes
    groups = code_tensor.shape[1] // group_size
    scale_tensor = torch.ones((code_tensor.shape[0], groups), dtype=torch.float32) if scales is None else scales
    anchor = AnchorW3(
        codes=code_tensor,
        scales=scale_tensor,
        qzeros=torch.full_like(scale_tensor, 3, dtype=torch.int64),
        group_size=group_size,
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


def _metric(*, cross: torch.Tensor | None = None, d: torch.Tensor | None = None, a: torch.Tensor | None = None) -> ArrowheadPullbackMetric:
    d_tensor = torch.ones(1, 2, 2) if d is None else d
    c_tensor = torch.zeros_like(d_tensor) if cross is None else cross
    a_tensor = torch.ones(d_tensor.shape[:2]) if a is None else a
    return ArrowheadPullbackMetric(d=d_tensor, c=c_tensor, a=a_tensor, group_size=d_tensor.shape[2])


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _solve(
    *,
    state: SliceState | None = None,
    dev_metric: ArrowheadPullbackMetric | None = None,
    audit_metric: ArrowheadPullbackMetric | None = None,
    dev_direction: torch.Tensor | None = None,
    audit_direction: torch.Tensor | None = None,
    limits: RoutingLimits | None = None,
    audit_epsilon: float = 0.0,
):
    actual_state = _state() if state is None else state
    actual_dev_metric = _metric() if dev_metric is None else dev_metric
    actual_audit_metric = actual_dev_metric if audit_metric is None else audit_metric
    code_n = actual_state.current.codes.numel()
    scale_n = actual_state.current.scales.numel()
    actual_dev_direction = torch.zeros(code_n + scale_n) if dev_direction is None else dev_direction
    actual_audit_direction = actual_dev_direction if audit_direction is None else audit_direction
    return solve_v11_with_v17_twofold_projection(
        module_name="m",
        state=actual_state,
        dev_mgda=_mgda(actual_dev_direction),
        audit_mgda=_mgda(actual_audit_direction),
        dev_metric=actual_dev_metric,
        audit_metric=actual_audit_metric,
        limits=_limits() if limits is None else limits,
        dev_statistics_contract="dev_fold_v1",
        audit_statistics_contract="audit_fold_v1",
        dev_statistics_hash=_sha("dev"),
        audit_statistics_hash=_sha("audit"),
        dev_fold_ids=("construction_row_0", "construction_row_1"),
        audit_fold_ids=("construction_row_2",),
        audit_epsilon=audit_epsilon,
    )


def test_disjoint_statistics_hash_is_required() -> None:
    state = _state()
    metric = _metric()
    common = _sha("same")
    with pytest.raises(ValueError, match="disjoint"):
        construct_v17_groups_from_v11_twofold(
            module_name="m",
            state=state,
            dev_mgda=_mgda(torch.zeros(6)),
            audit_mgda=_mgda(torch.zeros(6)),
            dev_metric=metric,
            audit_metric=metric,
            limits=_limits(),
            dev_statistics_contract="dev",
            audit_statistics_contract="audit",
            dev_statistics_hash=common,
            audit_statistics_hash=common,
            dev_fold_ids=("row0",),
            audit_fold_ids=("row1",),
        )

    with pytest.raises(ValueError, match="identities must be disjoint"):
        construct_v17_groups_from_v11_twofold(
            module_name="m",
            state=state,
            dev_mgda=_mgda(torch.zeros(6)),
            audit_mgda=_mgda(torch.zeros(6)),
            dev_metric=metric,
            audit_metric=metric,
            limits=_limits(),
            dev_statistics_contract="dev",
            audit_statistics_contract="audit",
            dev_statistics_hash=_sha("dev-overlap"),
            audit_statistics_hash=_sha("audit-overlap"),
            dev_fold_ids=("row0", "row1"),
            audit_fold_ids=("row1",),
        )


def test_dev_incumbent_reproduces_frozen_v11_dev_router() -> None:
    state = _state()
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.2, -0.1], [0.1, 0.0]]]),
        a=torch.tensor([[1.0, 1.0]]),
        group_size=2,
    )
    direction = torch.tensor([1.2, -1.1, 0.8, 0.2, 0.15, -0.2])
    limits = _limits(max_code_flips=2, max_scale_groups=1)

    result = _solve(state=state, dev_metric=metric, dev_direction=direction, limits=limits, audit_epsilon=10.0)
    v11 = route_bicardinality_supports(
        module_name="m",
        state=state,
        mgda=_mgda(direction),
        metric=metric,
        limits=limits,
    )

    assert result.fold_certificate.incumbent.dev_cost == pytest.approx(v11.surrogate_objective_delta, rel=2e-6, abs=2e-6)
    assert result.fold_certificate.incumbent.code_indices == v11.selected_code_indices
    assert tuple(int(x.rsplit("sg", 1)[1]) for x in result.fold_certificate.incumbent.scale_group_ids) == v11.selected_scale_group_indices


def test_robust_synergy_is_accepted_and_audit_harmful_synergy_falls_back() -> None:
    state = _state()
    dev_metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [-0.9, 0.0]]]),
        a=torch.tensor([[1.0, 1.0]]),
        group_size=2,
    )
    dev_direction = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.2])
    safe = _solve(state=state, dev_metric=dev_metric, dev_direction=dev_direction)

    assert safe.fold_certificate.status == "optimal"
    assert safe.certificate.selected_code_indices == (2,)
    assert safe.certificate.selected_scale_group_indices == (1,)

    audit_metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.0, 0.0], [4.0, 0.0]]]),
        a=torch.tensor([[1.0, 20.0]]),
        group_size=2,
    )
    harmful = _solve(
        state=state,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        dev_direction=dev_direction,
        audit_direction=torch.zeros(6),
    )

    assert harmful.fold_certificate.status == "incumbent_fallback"
    assert harmful.fold_certificate.selected == harmful.fold_certificate.incumbent
    assert harmful.certificate.selected_scale_group_indices == ()


def test_same_dev_direction_is_audited_even_when_audit_would_prefer_opposite_direction() -> None:
    state = _state()
    dev_direction = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    audit_direction = torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    result = _solve(
        state=state,
        dev_direction=dev_direction,
        audit_direction=audit_direction,
        limits=_limits(max_code_flips=1, max_scale_groups=0),
        audit_epsilon=10.0,
    )

    assert result.code_metadata[0].direction == 1
    assert result.code_metadata[0].audit_cost > 0.0
    assert result.certificate.audit_objective_delta == pytest.approx(result.code_metadata[0].audit_cost)


def test_padded_ids_keep_numeric_ties_above_nine_and_w3_boundaries() -> None:
    codes = torch.full((1, 12), 3, dtype=torch.int64)
    codes[0, 0] = 0
    codes[0, 11] = 7
    state = _state(codes=codes, group_size=1)
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 12, 1),
        c=torch.zeros(1, 12, 1),
        a=torch.ones(1, 12),
        group_size=1,
    )
    direction = torch.cat([torch.full((12,), 1.2), torch.zeros(12)])
    result = _solve(
        state=state,
        dev_metric=metric,
        dev_direction=direction,
        limits=_limits(max_code_flips=3, max_scale_groups=0),
        audit_epsilon=10.0,
    )

    assert result.certificate.selected_code_indices == (0, 1, 2)
    assert result.certificate.selected_code_directions == (1, 1, 1)
    assert all("c0000000000" in event_id for event_id in result.fold_certificate.selected.event_ids)

    boundary_groups, *_ = construct_v17_groups_from_v11_twofold(
        module_name="m",
        state=state,
        dev_mgda=_mgda(torch.cat([torch.tensor([-2.0] + [0.0] * 10 + [2.0]), torch.zeros(12)])),
        audit_mgda=_mgda(torch.zeros(24)),
        dev_metric=metric,
        audit_metric=metric,
        limits=_limits(max_code_flips=12, max_scale_groups=0),
        dev_statistics_contract="dev",
        audit_statistics_contract="audit",
        dev_statistics_hash=_sha("dev"),
        audit_statistics_hash=_sha("audit"),
        dev_fold_ids=("construction_row_0", "construction_row_1"),
        audit_fold_ids=("construction_row_2",),
    )
    events = {event.code_index: event.direction for group in boundary_groups for event in group.off_events}
    assert 0 not in events
    assert 11 not in events


def test_signed_fp16_dev_cast_scale_step_is_reused_on_audit() -> None:
    state = _state(scales=torch.tensor([[-1.0, 2.0]], dtype=torch.float16))
    result = _solve(
        state=state,
        dev_direction=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.3, -0.25]),
        limits=_limits(max_code_flips=0, max_scale_groups=2, max_abs_log_scale_step=0.25),
        audit_epsilon=10.0,
    )

    assert result.certificate.selected_scale_storage_dtype == "torch.float16"
    assert result.certificate.selected_scale_storage_values[0] < 0.0
    projected = reconstruct_v17_v11_qparam_step(state, dataclasses.asdict(result.certificate))
    assert tensor_sha256(projected) == result.certificate.projected_qparam_step_hash


def test_negative_later_audit_can_repair_earlier_audit_cost() -> None:
    state = _state()
    dev_metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[-0.8, 0.0], [0.0, 0.0]]]),
        a=torch.tensor([[1.0, 1.0]]),
        group_size=2,
    )
    audit_metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]]),
        a=torch.tensor([[40.0, 40.0]]),
        group_size=2,
    )
    result = _solve(
        state=state,
        dev_metric=dev_metric,
        audit_metric=audit_metric,
        dev_direction=torch.tensor([1.0, 0.0, 1.0, 0.0, 0.2, 0.0]),
        audit_direction=torch.zeros(6),
        limits=_limits(max_code_flips=2, max_scale_groups=1),
    )

    assert result.fold_certificate.selected.audit_cost <= result.fold_certificate.audit_threshold


def test_certificate_tamper_and_resigned_tamper_are_rejected() -> None:
    result = _solve(dev_direction=torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0]), audit_epsilon=10.0)

    assert (
        validate_v17_v11_fold_adapter_certificate(
            dataclasses.asdict(result.certificate),
            module_name="m",
            state=_state(),
            dev_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            audit_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            dev_metric=_metric(),
            audit_metric=_metric(),
            limits=_limits(),
            dev_statistics_contract="dev_fold_v1",
            audit_statistics_contract="audit_fold_v1",
            dev_statistics_hash=_sha("dev"),
            audit_statistics_hash=_sha("audit"),
            dev_fold_ids=("construction_row_0", "construction_row_1"),
            audit_fold_ids=("construction_row_2",),
            audit_epsilon=10.0,
        )
        == result.certificate
    )

    payload = dataclasses.asdict(result.certificate)
    payload["selected_code_indices"] = (99,)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_v17_v11_fold_adapter_certificate(
            payload,
            module_name="m",
            state=_state(),
            dev_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            audit_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            dev_metric=_metric(),
            audit_metric=_metric(),
            limits=_limits(),
            dev_statistics_contract="dev_fold_v1",
            audit_statistics_contract="audit_fold_v1",
            dev_statistics_hash=_sha("dev"),
            audit_statistics_hash=_sha("audit"),
            dev_fold_ids=("construction_row_0", "construction_row_1"),
            audit_fold_ids=("construction_row_2",),
            audit_epsilon=10.0,
        )

    resigned = dataclasses.replace(result.certificate, selected_code_indices=(99,))
    resigned = dataclasses.replace(resigned, certificate_hash=adapter_certificate_hash(resigned))
    with pytest.raises(ValueError, match="independent rebuild"):
        validate_v17_v11_fold_adapter_certificate(
            resigned,
            module_name="m",
            state=_state(),
            dev_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            audit_mgda=_mgda(torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0])),
            dev_metric=_metric(),
            audit_metric=_metric(),
            limits=_limits(),
            dev_statistics_contract="dev_fold_v1",
            audit_statistics_contract="audit_fold_v1",
            dev_statistics_hash=_sha("dev"),
            audit_statistics_hash=_sha("audit"),
            dev_fold_ids=("construction_row_0", "construction_row_1"),
            audit_fold_ids=("construction_row_2",),
            audit_epsilon=10.0,
        )


def test_adapter_result_exposes_no_hard_tensor_or_checkpoint_payload() -> None:
    result = _solve(dev_direction=torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.0]))
    payload = dataclasses.asdict(result.certificate)

    assert all(not isinstance(value, torch.Tensor) for value in payload.values())
    assert "hard_weight" not in repr(payload)
    assert "checkpoint" not in repr(payload).lower()
