from __future__ import annotations

import dataclasses

import pytest
import torch

from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    MaterializedSlice,
    SliceState,
    group_arrowhead_pullback_metric,
    reconstruction_gradients,
    scale_invariant_two_objective_mgda_metric,
    terminal_weight_gradients,
)
from research_propagation.pcqr_v11_module_router import RoutingLimits, route_bicardinality_supports
from research_propagation.pcqr_v11_streaming_statistics import (
    FoldStreamingRouteAccumulator,
    group_arrowhead_metric_from_input_energy,
    validate_streaming_route_certificate,
)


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
        codes=torch.tensor([[3, 2, 4, 3]], dtype=torch.int64),
        scales=torch.tensor([[1.0, -0.5]]),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float32,
    )
    current = anchor.materialize_anchor()
    return SliceState(anchor, current, _clone(current))


def _limits() -> RoutingLimits:
    return RoutingLimits(2, 1.0, 2, 1.0, 0.2, 1.0)


def test_streaming_metric_matches_concatenated_input_energy() -> None:
    state = _state()
    x0 = torch.tensor([[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -1.0, 0.5]])
    x1 = torch.tensor([[0.5, -0.5, 1.0, 0.0]])
    energy = torch.sum(x0.square(), dim=0) + torch.sum(x1.square(), dim=0)
    streaming = group_arrowhead_metric_from_input_energy(state, energy, damping=0.1)
    direct = group_arrowhead_pullback_metric(state.anchor_spec, state.current, torch.cat([x0, x1]), damping=0.1)
    assert torch.equal(streaming.d, direct.d)
    assert torch.equal(streaming.c, direct.c)
    assert torch.equal(streaming.a, direct.a)


def test_fold_streaming_route_matches_concatenated_route() -> None:
    state = _state()
    folds = [
        (
            torch.tensor([[1.0, 0.0, 0.5, -0.5], [0.0, 1.0, -1.0, 0.5]]),
            torch.tensor([[0.4], [-0.2]]),
            torch.tensor([[0.2, -0.1, 0.0, 0.1]]),
        ),
        (
            torch.tensor([[0.5, -0.5, 1.0, 0.0]]),
            torch.tensor([[0.3]]),
            torch.tensor([[-0.1, 0.0, 0.2, -0.2]]),
        ),
    ]
    accumulator = FoldStreamingRouteAccumulator.create(state)
    for x, y, terminal in folds:
        accumulator.add_reconstruction_fold(state, x=x, y_float=y)
        accumulator.add_terminal_fold(state, terminal_weight_grad=terminal, token_count=x.shape[0])
    streaming = accumulator.route(module_name="layer.stream", state=state, limits=_limits(), damping=0.1)

    x_all = torch.cat([fold[0] for fold in folds])
    y_all = torch.cat([fold[1] for fold in folds])
    terminal_mean = torch.stack([fold[2] for fold in folds]).mean(dim=0)
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x_all, damping=0.1)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x_all, y_all)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_mean)
    mgda = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric, abs_norm_eps=1e-12, rel_norm_eps=0.0)
    direct = route_bicardinality_supports(
        module_name="layer.stream",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(),
        reconstruction_qparam_grad=g_r,
        terminal_qparam_grad=g_t,
    )

    assert streaming.selected_code_indices == direct.selected_code_indices
    assert streaming.selected_code_directions == direct.selected_code_directions
    assert streaming.selected_scale_group_indices == direct.selected_scale_group_indices
    assert streaming.surrogate_objective_delta == pytest.approx(direct.surrogate_objective_delta, rel=1e-6, abs=1e-6)
    assert streaming.projected_qparam_step_hash == direct.projected_qparam_step_hash
    assert streaming.projected_terminal_linear_delta == pytest.approx(direct.projected_terminal_linear_delta)
    assert streaming.continuous_terminal_linear_delta == pytest.approx(direct.continuous_terminal_linear_delta)
    assert streaming.statistics_reduction_contract.endswith("terminal_fold_mean")
    assert streaming.routing_statistics_hash == accumulator.statistics_hash()
    summary = accumulator.summary()
    assert summary["dense_activation_bytes_retained"] == 0
    assert summary["reconstruction_folds"] == summary["terminal_folds"] == 2
    assert accumulator.statistics_hash() == accumulator.statistics_hash()


def test_streaming_accumulator_rejects_state_drift_and_unbalanced_folds() -> None:
    state = _state()
    accumulator = FoldStreamingRouteAccumulator.create(state)
    x = torch.eye(4)
    y = torch.zeros((4, 1))
    accumulator.add_reconstruction_fold(state, x=x, y_float=y)
    with pytest.raises(ValueError, match="requires"):
        accumulator.route(module_name="bad", state=state, limits=_limits(), damping=0.1)
    accumulator.add_terminal_fold(
        state,
        terminal_weight_grad=torch.zeros_like(state.current.hard_weight),
        token_count=x.shape[0],
    )
    accumulator.add_terminal_fold(
        state,
        terminal_weight_grad=torch.zeros_like(state.current.hard_weight),
        token_count=x.shape[0],
    )
    with pytest.raises(ValueError, match="fold counts"):
        accumulator.route(module_name="bad", state=state, limits=_limits(), damping=0.1)

    drifted = _state()
    changed = _clone(drifted.current)
    changed.codes[0, 0] += 1
    drifted.current = changed
    with pytest.raises(ValueError, match="current state drifted"):
        accumulator.add_terminal_fold(
            drifted,
            terminal_weight_grad=torch.zeros_like(drifted.current.hard_weight),
            token_count=x.shape[0],
        )


@pytest.mark.parametrize("bad_energy", [torch.tensor([1.0, -1.0, 0.0, 0.0]), torch.full((4,), float("nan"))])
def test_streaming_metric_rejects_invalid_energy(bad_energy: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        group_arrowhead_metric_from_input_energy(_state(), bad_energy, damping=0.1)


def test_summary_hash_changes_with_fold_statistics() -> None:
    state = _state()
    accumulator = FoldStreamingRouteAccumulator.create(state)
    before = accumulator.statistics_hash()
    accumulator.add_terminal_fold(
        state,
        terminal_weight_grad=torch.ones_like(state.current.hard_weight),
        token_count=1,
    )
    after = accumulator.statistics_hash()
    assert before != after
    assert dataclasses.asdict(accumulator)["terminal_folds"] == 1


def test_terminal_sum_reduction_matches_direct_sum_certificate_scalars() -> None:
    state = _state()
    folds = [
        (
            torch.tensor([[1.0, 0.0, 0.5, -0.5]]),
            torch.tensor([[0.4]]),
            torch.tensor([[0.2, -0.1, 0.0, 0.1]]),
        ),
        (
            torch.tensor([[0.5, -0.5, 1.0, 0.0]]),
            torch.tensor([[0.3]]),
            torch.tensor([[-0.1, 0.0, 0.2, -0.2]]),
        ),
        (
            torch.tensor([[0.0, 0.5, -0.5, 1.0]]),
            torch.tensor([[-0.1]]),
            torch.tensor([[0.05, 0.1, -0.1, 0.0]]),
        ),
    ]
    accumulator = FoldStreamingRouteAccumulator.create(state)
    for x, y, terminal in folds:
        accumulator.add_reconstruction_fold(state, x=x, y_float=y)
        accumulator.add_terminal_fold(state, terminal_weight_grad=terminal, token_count=x.shape[0])
    streaming = accumulator.route(
        module_name="layer.sum",
        state=state,
        limits=_limits(),
        damping=0.1,
        terminal_reduction="sum",
    )

    x_all = torch.cat([fold[0] for fold in folds])
    y_all = torch.cat([fold[1] for fold in folds])
    terminal_sum = torch.stack([fold[2] for fold in folds]).sum(dim=0)
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x_all, damping=0.1)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x_all, y_all)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_sum)
    mgda = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric, abs_norm_eps=1e-12, rel_norm_eps=0.0)
    direct = route_bicardinality_supports(
        module_name="layer.sum",
        state=state,
        mgda=mgda,
        metric=metric,
        limits=_limits(),
        reconstruction_qparam_grad=g_r,
        terminal_qparam_grad=g_t,
    )
    assert streaming.projected_qparam_step_hash == direct.projected_qparam_step_hash
    assert streaming.projected_terminal_linear_delta == pytest.approx(direct.projected_terminal_linear_delta)
    assert streaming.continuous_terminal_linear_delta == pytest.approx(direct.continuous_terminal_linear_delta)
    assert streaming.statistics_reduction_contract.endswith("terminal_fold_sum")


def test_streaming_contract_is_deterministic_without_claiming_concat_bit_identity() -> None:
    state = _state()
    folds = [
        (torch.tensor([[0.1, 0.2, 0.3, 0.4]]), torch.tensor([[0.2]]), torch.ones((1, 4)) * 0.1),
        (torch.arange(12, dtype=torch.float32).reshape(3, 4) / 13, torch.zeros((3, 1)), torch.ones((1, 4)) * 0.2),
        (torch.arange(8, dtype=torch.float32).reshape(2, 4) / 11, torch.ones((2, 1)) * -0.1, torch.ones((1, 4)) * -0.1),
    ]
    certificates = []
    for _ in range(2):
        accumulator = FoldStreamingRouteAccumulator.create(state)
        for x, y, terminal in folds:
            accumulator.add_reconstruction_fold(state, x=x, y_float=y)
            accumulator.add_terminal_fold(state, terminal_weight_grad=terminal, token_count=x.shape[0])
        certificates.append(
            accumulator.route(
                module_name="layer.fold_contract",
                state=state,
                limits=_limits(),
                damping=0.1,
                terminal_reduction="sum",
            )
        )
    assert certificates[0].certificate_hash == certificates[1].certificate_hash
    assert certificates[0].statistics_reduction_contract.endswith("terminal_fold_sum")


def test_summary_rejects_rebound_buffer_with_hidden_parent_storage() -> None:
    state = _state()
    accumulator = FoldStreamingRouteAccumulator.create(state)
    parent = torch.zeros(40, dtype=torch.float32)
    accumulator.input_energy = parent[:4]
    with pytest.raises(ValueError, match="retains storage beyond"):
        accumulator.summary()


def test_streaming_validator_rejects_reduction_and_statistics_hash_rebinding() -> None:
    state = _state()
    accumulator = FoldStreamingRouteAccumulator.create(state)
    x = torch.eye(4)
    accumulator.add_reconstruction_fold(state, x=x, y_float=torch.zeros((4, 1)))
    accumulator.add_terminal_fold(
        state,
        terminal_weight_grad=torch.ones_like(state.current.hard_weight),
        token_count=x.shape[0],
    )
    certificate = accumulator.route(
        module_name="layer.bound",
        state=state,
        limits=_limits(),
        damping=0.1,
        terminal_reduction="mean",
    )
    validate_streaming_route_certificate(
        module_name="layer.bound",
        state=state,
        accumulator=accumulator,
        certificate=certificate,
        terminal_reduction="mean",
    )

    forged_contract = dataclasses.replace(
        certificate,
        statistics_reduction_contract=certificate.statistics_reduction_contract.replace("mean", "sum"),
        certificate_hash="",
    )
    from research_propagation.pcqr_v11_module_router import route_certificate_hash

    forged_contract = dataclasses.replace(
        forged_contract,
        certificate_hash=route_certificate_hash(forged_contract),
    )
    with pytest.raises(ValueError, match="reduction contract mismatch"):
        validate_streaming_route_certificate(
            module_name="layer.bound",
            state=state,
            accumulator=accumulator,
            certificate=forged_contract,
            terminal_reduction="mean",
        )

    forged_hash = dataclasses.replace(certificate, routing_statistics_hash="0" * 64, certificate_hash="")
    forged_hash = dataclasses.replace(forged_hash, certificate_hash=route_certificate_hash(forged_hash))
    with pytest.raises(ValueError, match="statistics hash mismatch"):
        validate_streaming_route_certificate(
            module_name="layer.bound",
            state=state,
            accumulator=accumulator,
            certificate=forged_hash,
            terminal_reduction="mean",
        )
