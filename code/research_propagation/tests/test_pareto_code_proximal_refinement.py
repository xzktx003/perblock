from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from consumer_projection import project_parameter_gradients  # noqa: E402
from pareto_code_proximal_refinement import (  # noqa: E402
    AnchorW3,
    ArrowheadPullbackMetric,
    MGDAResult,
    MaterializedSlice,
    ProximalTrial,
    SliceState,
    RadiusPolicy,
    TrialKind,
    TrustRegionLimits,
    arrowhead_quadratic_objective,
    build_bicardinality_hard_proposal,
    build_direct_proximal_trial,
    build_fallback_trial,
    build_budgeted_hard_proposal,
    build_pcqr_pipeline_trial,
    build_pcqr_v10_pipeline_trial,
    build_pcqr_v101_pipeline_trial,
    build_pcqr_v102_pipeline_trial,
    bicardinality_clipped_target_step,
    closed_form_two_objective_mgda,
    continuous_terminal_delta_from_target,
    diagonal_pullback_metric,
    direct_response_sse_delta,
    evaluate_trust_gates,
    exact_response_sse_delta,
    group_arrowhead_pullback_metric,
    hard_materialization_bias_bound,
    materialize_w3_slice,
    qparam_step_from_current_to_trial,
    reconstruction_gradients,
    round_ste_surrogate,
    run_transactional_round,
    tensor_sha256,
    terminal_weight_gradients,
    scale_invariant_two_objective_mgda_metric,
    two_objective_mgda_metric,
    trial_certificate_hash,
    validate_materialized_slice,
    validate_trial_certificate,
)


def _anchor() -> AnchorW3:
    return AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
        scales=torch.ones((1, 2)),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
    )


def _clone(materialized: MaterializedSlice) -> MaterializedSlice:
    return MaterializedSlice(
        codes=materialized.codes.clone(),
        scales=materialized.scales.detach().clone(),
        qzeros=materialized.qzeros.clone(),
        hard_weight=materialized.hard_weight.detach().clone(),
        surrogate_weight=materialized.surrogate_weight.detach().clone(),
    )


def _state() -> SliceState:
    anchor = _anchor()
    anchor_slice = anchor.materialize_anchor()
    return SliceState(anchor, anchor_slice, _clone(anchor_slice))


def _mgda_for_direction(anchor: AnchorW3, direction: torch.Tensor) -> MGDAResult:
    expected = anchor.codes.numel() + anchor.scales.numel()
    assert direction.numel() == expected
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


def _single_code_trial(state: SliceState, code_index: int = 0, step: float = 0.6) -> ProximalTrial:
    direction = torch.zeros(state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel())
    direction[code_index] = step
    return build_direct_proximal_trial(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        alpha=1.0,
        continuous_terminal_delta=-0.1,
    )


def _run_round(
    state: SliceState,
    trial: ProximalTrial,
    *,
    y_first: float = 1.0,
    terminal_grad: torch.Tensor | None = None,
    true_end: float = 0.9,
    true_start: float = 1.0,
    policy: RadiusPolicy | None = None,
    limits: TrustRegionLimits | None = None,
):
    return run_transactional_round(
        state,
        trial,
        x=torch.eye(4),
        y_float=torch.tensor([[y_first], [0.0], [0.0], [0.0]]),
        fp_weight=torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
        terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]) if terminal_grad is None else terminal_grad,
        limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9) if limits is None else limits,
        radius_policy=RadiusPolicy() if policy is None else policy,
        true_terminal_risk=lambda _: true_end,
        true_terminal_start=true_start,
    )


def test_anchor_centered_w3_default_domain_theta_zero_and_ste_surrogate():
    anchor = AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int16),
        scales=torch.ones((1, 2), dtype=torch.bfloat16),
        qzeros=torch.full((1, 2), 3, dtype=torch.int16),
        group_size=2,
    )
    nu = torch.zeros_like(anchor.codes, dtype=torch.float32, requires_grad=True)
    sigma = torch.zeros_like(anchor.scales, dtype=torch.float32, requires_grad=True)

    materialized = materialize_w3_slice(anchor, nu, sigma)
    assert torch.equal(materialized.codes, anchor.codes)
    assert torch.equal(materialized.qzeros, anchor.qzeros)
    assert materialized.codes.dtype == anchor.codes.dtype
    assert materialized.scales.dtype == anchor.scales.dtype
    assert materialized.qzeros.dtype == anchor.qzeros.dtype
    assert tensor_sha256(materialized.codes) == tensor_sha256(anchor.codes)
    assert tensor_sha256(materialized.scales) == tensor_sha256(anchor.scales)
    assert tensor_sha256(materialized.qzeros) == tensor_sha256(anchor.qzeros)
    assert torch.equal(materialized.hard_weight, torch.zeros_like(materialized.hard_weight))
    assert torch.allclose(materialized.scales, anchor.scales)

    materialized.surrogate_weight.sum().backward()
    assert nu.grad is not None
    assert sigma.grad is not None
    assert torch.count_nonzero(nu.grad).item() == nu.numel()

    offset = torch.tensor([0.49], requires_grad=True)
    rounded = round_ste_surrogate(offset)
    assert rounded.item() == pytest.approx(0.0)
    rounded.backward()
    assert offset.grad.item() == pytest.approx(1.0)


def test_log_scale_groupwise_exp_and_w3_clipping_are_hard_materialized():
    anchor = _anchor()
    nu = torch.tensor([[0.6, -0.6, 8.0, -8.0]])
    sigma = torch.tensor([[0.25, -0.25]])

    materialized = materialize_w3_slice(anchor, nu, sigma)
    assert torch.equal(materialized.codes, torch.tensor([[4, 2, 7, 0]]))
    assert torch.allclose(materialized.scales, anchor.scales * torch.exp(sigma))
    expected = (torch.tensor([[1.0, -1.0]]) * materialized.scales[:, :1]).to(torch.bfloat16).float()
    assert torch.equal(materialized.hard_weight[:, :2], expected)


def test_mgda_closed_form_matches_grid_random_metric_and_reports_kkt_residual():
    g_r = torch.tensor([1.0, -0.5, 0.25])
    g_t = torch.tensor([-0.25, 1.5, 0.5])
    metric = torch.tensor([0.7, 3.0, 11.0])

    result = closed_form_two_objective_mgda(g_r, g_t, metric)
    assert result.accepted
    assert result.g_r_dot_d < 0
    assert result.g_t_dot_d < 0
    assert result.kkt_stationarity < 1e-6

    grid = torch.linspace(0, 1, 5001)
    values = []
    for lambd in grid:
        combined = lambd * g_r + (1 - lambd) * g_t
        values.append(torch.sum(combined.square() / metric).item())
    assert result.lambd == pytest.approx(float(grid[int(torch.argmin(torch.tensor(values)))].item()), abs=5e-4)


@pytest.mark.parametrize(
    ("g_r", "g_t", "reason"),
    [
        (torch.zeros(2), torch.ones(2), "zero_gradient_rejected"),
        (torch.ones(2), torch.ones(2) + 1e-14, "near_degenerate_denominator_rejected"),
        (torch.tensor([1.0, 0.0]), torch.tensor([2.0, 0.0]), "boundary_solution_rejected"),
        (torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0]), "no_common_descent_rejected"),
    ],
)
def test_mgda_rejects_zero_near_degenerate_boundary_and_no_common_cases(g_r, g_t, reason):
    result = closed_form_two_objective_mgda(g_r, g_t, torch.ones_like(g_r))
    assert not result.accepted
    assert result.reason == reason


def test_arrowhead_metric_matches_dense_solve_inner_mgda_and_schur_formula():
    state = _state()
    x = torch.tensor([[1.0, 2.0, 0.5, 1.5], [0.25, -1.0, 2.0, 0.5]])
    moved = _single_code_trial(state).materialized
    metric = group_arrowhead_pullback_metric(state.anchor_spec, moved, x, damping=0.25)
    dense = metric.dense_matrix()
    vector = torch.arange(metric.numel, dtype=torch.float32) / 10.0 + 0.1
    dense_solve = torch.linalg.solve(dense, vector.double()).float()
    assert torch.allclose(metric.solve(vector), dense_solve, atol=1e-5, rtol=1e-5)
    assert metric.inner_inv(vector, vector).item() == pytest.approx(float(vector @ dense_solve), rel=1e-5)
    assert torch.count_nonzero(metric.c).item() > 0
    h = torch.sum(x.float().square(), dim=0).repeat(state.anchor_spec.codes.shape[0], 1).reshape_as(metric.d)
    w = moved.hard_weight.float().reshape_as(metric.d)
    s = state.anchor_spec.expand_group_tensor(moved.scales).float().reshape_as(metric.d)
    assert torch.allclose(metric.schur(), metric.schur_formula(h, w, s, 0.25), atol=1e-6)
    assert torch.all(metric.schur() > 0)

    g_r = torch.tensor([1.0, 0.2, -0.4, 0.3, 0.1, -0.2])
    g_t = torch.tensor([-0.2, 1.1, 0.5, -0.3, 0.4, 0.2])
    mgda = two_objective_mgda_metric(g_r, g_t, metric)
    dense_metric = DiagonalDenseForTest(dense.float())
    dense_mgda = two_objective_mgda_metric(g_r, g_t, dense_metric)
    assert mgda.lambd == pytest.approx(dense_mgda.lambd, abs=1e-6)
    assert torch.allclose(mgda.direction, dense_mgda.direction, atol=1e-5)


class DiagonalDenseForTest:
    def __init__(self, matrix: torch.Tensor) -> None:
        self.matrix = matrix

    def solve(self, vector: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(self.matrix.double(), vector.double()).float()

    def inner_inv(self, lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return torch.sum(lhs.float() * self.solve(rhs))


def test_diagonal_pullback_metric_and_pipeline_builder_connect_gradients_to_hard_trial():
    state = _state()
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    terminal_weight_grad = torch.tensor([[0.0, -2.0, 0.0, 0.0]])

    metric = diagonal_pullback_metric(state.anchor_spec, state.current, x, mu=0.25)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    assert metric.numel() == state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel()
    assert torch.all(metric > 0)
    assert g_r[0].item() == pytest.approx(-2.0)
    assert g_t[1].item() == pytest.approx(-2.0)

    trial = build_pcqr_pipeline_trial(
        state,
        x=x,
        y_float=y_float,
        terminal_weight_grad=terminal_weight_grad,
        max_code_flips=1,
        max_flip_fraction=0.25,
        scale_alpha=0.75,
        damping=0.25,
    )
    assert trial.mgda is not None
    assert trial.mgda.accepted
    assert trial.continuous_terminal_delta == pytest.approx(trial.effective_alpha * trial.mgda.g_t_dot_d)
    assert torch.count_nonzero(trial.materialized.codes != state.current.codes).item() >= 1
    validate_materialized_slice(state.anchor_spec, trial.materialized, reference_qzeros=state.anchor.qzeros)


def test_direct_proximal_direction_is_not_legacy_parameter_projection_direction():
    g_r = torch.tensor([1.0, 0.0])
    g_t = torch.tensor([0.0, 2.0])
    metric = torch.tensor([1.0, 4.0])

    mgda = closed_form_two_objective_mgda(g_r, g_t, metric)
    legacy = project_parameter_gradients((g_t,), (g_r,), anchor_strength=0.0).gradients[0]

    assert mgda.accepted
    assert torch.allclose(mgda.direction, torch.tensor([-0.5, -0.25]))
    assert torch.allclose(-legacy, torch.tensor([-0.0, -2.0]))
    assert not torch.allclose(mgda.direction, -legacy)


def test_exact_hard_qdq_response_delta_equals_direct_recompute_term_by_term():
    x = torch.tensor([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0]])
    y_float = torch.tensor([[0.25, -0.5], [1.0, 0.75]])
    current_weight = torch.tensor([[0.0, 0.5, -0.5], [1.0, -1.0, 0.0]])
    trial_weight = torch.tensor([[0.5, 0.5, -0.5], [1.0, -0.5, 0.0]])
    residual = x @ current_weight.T - y_float
    delta_weight = trial_weight - current_weight

    exact_delta = exact_response_sse_delta(x, residual, delta_weight)
    direct_delta = direct_response_sse_delta(x, y_float, current_weight, trial_weight)
    assert exact_delta.item() == pytest.approx(direct_delta.item(), abs=1e-7)


def test_trust_denominator_uses_fixed_fp_anchor_baseline_for_first_nonzero_step():
    state = _state()
    trial = _single_code_trial(state)
    x = torch.eye(4)
    fp_weight = torch.tensor([[2.0, 0.0, 0.0, 0.0]])
    trust = evaluate_trust_gates(
        x=x,
        fp_weight=fp_weight,
        anchor_weight=state.anchor.hard_weight,
        current_weight=state.current.hard_weight,
        trial_weight=trial.materialized.hard_weight,
        anchor_codes=state.anchor.codes,
        current_codes=state.current.codes,
        trial_codes=trial.materialized.codes,
        anchor_scales=state.anchor.scales,
        current_scales=state.current.scales,
        trial_scales=trial.materialized.scales,
        limits=TrustRegionLimits(0.25, 0.25, 0.3, 0.3),
    )
    assert trust.accepted
    assert trust.step_code_flip_count == 1
    assert trust.anchor_code_flip_count == 1
    assert trust.response_denominator == pytest.approx(4.0)
    assert trust.step_response_numerator == pytest.approx(1.0)
    assert trust.step_response_ratio == pytest.approx(0.25)


def test_hard_materialization_bias_bound_layers_bound_actual_error_random_and_response():
    torch.manual_seed(0)
    state = _state()
    x = torch.tensor([[1.0, -2.0, 0.5, 1.5], [0.25, 1.0, -1.0, 2.0]])
    for _ in range(20):
        direction = torch.randn(state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel()) * 0.35
        continuous = 0.7 * direction
        d_nu = continuous[: state.anchor_spec.codes.numel()].reshape_as(state.anchor_spec.codes)
        d_sigma = continuous[state.anchor_spec.codes.numel() :].reshape_as(state.anchor_spec.scales)
        trial = materialize_w3_slice(state.anchor_spec, d_nu, d_sigma)
        bound = hard_materialization_bias_bound(state.anchor_spec, state.current, trial, continuous, x=x)
        assert bound.element_bound_satisfied
        assert bound.response_bound_satisfied
        assert bound.max_projection_rounding_error >= 0
        assert bound.max_real_exp_remainder >= 0
        assert bound.max_scale_storage_cast_error >= 0
        assert bound.max_product_cast_error >= 0
        assert bound.tightness >= 0


def test_hard_materialization_bias_bound_bf16_random_strict_audit_uses_tolerance():
    torch.manual_seed(123)
    anchor = AnchorW3(
        codes=torch.randint(1, 7, (3, 8), dtype=torch.int64),
        scales=(torch.randn(3, 2) * 0.05 + 0.01).to(torch.bfloat16),
        qzeros=torch.full((3, 2), 3, dtype=torch.int64),
        group_size=4,
    )
    current = anchor.materialize_anchor()
    x = torch.randn(5, 8).to(torch.bfloat16).float()
    for _ in range(50):
        step = torch.randn(anchor.codes.numel() + anchor.scales.numel()) * 0.45
        d_nu = step[: anchor.codes.numel()].reshape_as(anchor.codes)
        d_sigma = step[anchor.codes.numel() :].reshape_as(anchor.scales)
        trial = materialize_w3_slice(anchor, d_nu, d_sigma)
        bound = hard_materialization_bias_bound(anchor, current, trial, step, x=x)
        assert bound.element_bound_satisfied
        assert bound.response_bound_satisfied


def test_budgeted_hard_proposal_uses_metric_prox_exact_b_stable_ties_and_legal_edges():
    state = _state()
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, torch.eye(4), damping=0.25)
    direction = torch.tensor([2.0, 2.0, 1.0, -1.0, 0.0, 0.0])
    trial = build_budgeted_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        metric=metric,
        max_code_flips=2,
        max_flip_fraction=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert trial.selected_code_indices == (0, 1)
    assert torch.equal(trial.materialized.codes, torch.tensor([[4, 4, 3, 3]]))

    edge_anchor = AnchorW3(
        codes=torch.tensor([[7, 0, 3, 3]], dtype=torch.int64),
        scales=torch.ones(1, 2),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
    )
    edge_anchor_slice = edge_anchor.materialize_anchor()
    edge_state = SliceState(edge_anchor, edge_anchor_slice, _clone(edge_anchor_slice))
    edge_metric = group_arrowhead_pullback_metric(edge_anchor, edge_state.current, torch.eye(4), damping=0.25)
    edge_direction = torch.tensor([2.0, -2.0, 1.0, -1.0, 0.0, 0.0])
    edge_trial = build_budgeted_hard_proposal(
        edge_state,
        _mgda_for_direction(edge_anchor, edge_direction),
        metric=edge_metric,
        max_code_flips=4,
        max_flip_fraction=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert 0 not in edge_trial.selected_code_indices
    assert 1 not in edge_trial.selected_code_indices


def test_conditional_metric_prox_enumerates_both_signs_and_radius_can_clear_flips():
    state = _state()
    state.trust_radius = 1.0
    negative_weight = materialize_w3_slice(
        state.anchor_spec,
        torch.tensor([[-0.6, 0.0, 0.0, 0.0]]),
        torch.zeros_like(state.anchor_spec.scales),
    )
    metric = group_arrowhead_pullback_metric(state.anchor_spec, negative_weight, torch.eye(4), damping=0.25)
    direction = torch.tensor([0.1, 0.0, 0.0, 0.0, 10.0, 0.0])
    trial = build_budgeted_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        metric=metric,
        max_code_flips=1,
        max_flip_fraction=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert trial.selected_code_indices == (0,)
    assert trial.selected_code_directions == (-1,)

    small_radius_state = _state()
    small_radius_state.trust_radius = 0.05
    small_metric = group_arrowhead_pullback_metric(small_radius_state.anchor_spec, small_radius_state.current, torch.eye(4), damping=0.25)
    small_trial = build_budgeted_hard_proposal(
        small_radius_state,
        _mgda_for_direction(small_radius_state.anchor_spec, torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        metric=small_metric,
        max_code_flips=1,
        max_flip_fraction=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert small_trial.effective_alpha == pytest.approx(0.05)
    assert small_trial.selected_code_indices == ()
    assert torch.equal(small_trial.materialized.codes, small_radius_state.current.codes)


def test_adaptive_radius_distinguishes_low_pred_trust_reject_and_incumbent_rollback():
    low_state = _state()
    low_trial = _single_code_trial(low_state)
    low = _run_round(
        low_state,
        low_trial,
        terminal_grad=torch.tensor([[-1e-10, 0.0, 0.0, 0.0]]),
        true_start=1.0,
        true_end=0.99,
        policy=RadiusPolicy(min_pred_magnitude=1e-6),
    )
    assert low.success
    assert low.decision == "commit_no_expand_low_pred"
    assert low.rho is None
    assert low.radius_after == pytest.approx(low.radius_before)

    rho_state = _state()
    rho_trial = _single_code_trial(rho_state)
    rho = _run_round(
        rho_state,
        rho_trial,
        terminal_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        true_start=1.0,
        true_end=0.9,
        policy=RadiusPolicy(accept_threshold=0.25),
    )
    assert rho.kind is TrialKind.ROLLBACK
    assert rho.reason == "trust_model_rho_below_threshold"
    assert rho.radius_after < rho.radius_before

    bad_state = _state()
    bad_trial = _single_code_trial(bad_state)
    bad = _run_round(
        bad_state,
        bad_trial,
        terminal_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        true_start=1.0,
        true_end=1.1,
    )
    assert bad.kind is TrialKind.ROLLBACK
    assert bad.reason == "incumbent_true_terminal_worsened"


def test_transaction_commits_builder_trial_with_recomputed_delta_and_receipt_details():
    state = _state()
    trial = _single_code_trial(state)
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    fp_weight = torch.tensor([[2.0, 0.0, 0.0, 0.0]])

    receipt = run_transactional_round(
        state,
        trial,
        x=x,
        y_float=y_float,
        fp_weight=fp_weight,
        terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        limits=TrustRegionLimits(0.25, 0.25, 0.3, 0.3),
        radius_policy=RadiusPolicy(),
        true_terminal_risk=lambda _: 0.0,
        true_terminal_start=1.0,
    )

    assert receipt.kind is TrialKind.NONZERO
    assert receipt.success
    assert receipt.reconstruction_delta == pytest.approx(-1.0)
    assert receipt.direct_reconstruction_delta == pytest.approx(-1.0)
    assert receipt.trust is not None
    assert receipt.trust.step_code_flip_count == 1
    assert receipt.trial_hash == state.current_hash()
    assert receipt.anchor_hash_before == receipt.anchor_hash_after
    assert receipt.true_terminal_calls == 1


def test_transaction_rejects_arbitrary_trial_fake_delta_qzero_and_weight_inconsistency():
    state = _state()
    trial = _single_code_trial(state)
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    fp_weight = torch.tensor([[2.0, 0.0, 0.0, 0.0]])

    forged = dataclasses.replace(trial, _builder_token=None)
    with pytest.raises(ValueError, match="created by"):
        run_transactional_round(
            state,
            forged,
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=0.0,
        )

    fake_delta = dataclasses.replace(trial, claimed_reconstruction_delta=123.0)
    receipt = _run_round(state, fake_delta)
    assert receipt.kind is TrialKind.REJECT
    assert receipt.reason == "external_reconstruction_delta_claim_mismatch"

    metadata_tampered = dataclasses.replace(trial, radius_at_build=trial.radius_at_build + 0.1)
    with pytest.raises(ValueError, match="certificate"):
        _run_round(state, metadata_tampered)

    bad_qzero = dataclasses.replace(
        trial.materialized,
        qzeros=trial.materialized.qzeros.clone().add(1),
    )
    with pytest.raises(ValueError, match="qzeros"):
        run_transactional_round(
            state,
            dataclasses.replace(trial, materialized=bad_qzero),
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=0.0,
        )

    bad_weight = dataclasses.replace(
        trial.materialized,
        hard_weight=trial.materialized.hard_weight.clone().add(1.0),
    )
    with pytest.raises(ValueError, match="hard_weight"):
        run_transactional_round(
            state,
            dataclasses.replace(trial, materialized=bad_weight),
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=0.0,
        )


def test_transaction_rejects_code_range_nonpositive_scale_surrogate_gate_and_rollback():
    state = _state()
    trial = _single_code_trial(state)
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
    fp_weight = torch.tensor([[2.0, 0.0, 0.0, 0.0]])

    bad_code = dataclasses.replace(trial.materialized, codes=torch.tensor([[8, 3, 3, 3]]))
    with pytest.raises(ValueError, match="outside"):
        run_transactional_round(
            state,
            dataclasses.replace(trial, materialized=bad_code),
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=0.0,
        )

    bad_scale = dataclasses.replace(trial.materialized, scales=torch.tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="nonzero"):
        run_transactional_round(
            state,
            dataclasses.replace(trial, materialized=bad_scale),
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=0.0,
        )

    receipt = _run_round(state, trial, terminal_grad=torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert receipt.kind is TrialKind.REJECT
    assert receipt.reason == "hard_terminal_linear_gate_rejected"
    assert receipt.continuous_terminal_delta < 0
    assert receipt.hard_terminal_linear_delta > 0
    assert receipt.true_terminal_calls == 0

    before = state.current_hash()
    calls = {"count": 0}

    def true_terminal(_: MaterializedSlice) -> float:
        calls["count"] += 1
        return 1.25

    rollback = run_transactional_round(
        state,
        trial,
        x=x,
        y_float=y_float,
        fp_weight=fp_weight,
        terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
        radius_policy=RadiusPolicy(),
        true_terminal_risk=true_terminal,
        true_terminal_start=1.0,
    )
    assert rollback.kind is TrialKind.ROLLBACK
    assert rollback.rollback
    assert rollback.true_terminal_calls == 1
    assert calls["count"] == 1
    assert state.current_hash() == before


def test_transaction_validates_terminal_finiteness_tolerance_and_callback_mutation():
    state = _state()
    trial = _single_code_trial(state)
    with pytest.raises(ValueError, match="terminal_tolerance"):
        run_transactional_round(
            state,
            trial,
            x=torch.eye(4),
            y_float=torch.tensor([[1.0], [0.0], [0.0], [0.0]]),
            fp_weight=torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=lambda _: 0.0,
            true_terminal_start=1.0,
            terminal_tolerance=-1e-6,
        )
    with pytest.raises(ValueError, match="finite"):
        _run_round(state, trial, true_start=float("nan"))
    with pytest.raises(ValueError, match="terminal_weight_grad"):
        _run_round(state, trial, terminal_grad=torch.ones(1, 3))

    nan_state = _state()
    nan_trial = _single_code_trial(nan_state)
    with pytest.raises(ValueError, match="NaN|Inf"):
        _run_round(nan_state, nan_trial, true_end=float("nan"))
    assert nan_state.current_hash() == nan_trial.source_current_hash

    mutate_state = _state()
    mutate_trial = _single_code_trial(mutate_state)

    def mutate_current(current: MaterializedSlice) -> float:
        current.codes[0, 0] = 5
        return 0.0

    with pytest.raises(ValueError, match="mutated current"):
        run_transactional_round(
            mutate_state,
            mutate_trial,
            x=torch.eye(4),
            y_float=torch.tensor([[1.0], [0.0], [0.0], [0.0]]),
            fp_weight=torch.tensor([[2.0, 0.0, 0.0, 0.0]]),
            terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
            limits=TrustRegionLimits(1.0, 1.0, 1e9, 1e9),
            radius_policy=RadiusPolicy(),
            true_terminal_risk=mutate_current,
            true_terminal_start=1.0,
        )
    assert mutate_state.current_hash() == mutate_trial.source_current_hash


def test_zero_fallback_anchor_mutation_and_alias_failures_are_rejected():
    state = _state()
    zero_direction = torch.zeros(state.anchor_spec.codes.numel() + state.anchor_spec.scales.numel())
    zero_trial = build_direct_proximal_trial(
        state,
        _mgda_for_direction(state.anchor_spec, zero_direction),
        alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    receipt = _run_round(state, zero_trial, y_first=0.0, true_start=0.0, true_end=0.0)
    assert receipt.kind is TrialKind.ZERO

    fallback = build_fallback_trial(state)
    fallback_receipt = _run_round(state, fallback, y_first=0.0, true_start=0.0, true_end=0.0)
    assert fallback_receipt.kind is TrialKind.FALLBACK
    assert not fallback_receipt.success

    state.anchor.codes[0, 0] = 4
    with pytest.raises(ValueError, match="anchor mutation"):
        state.assert_anchor_unchanged()

    anchor = _anchor().materialize_anchor()
    with pytest.raises(ValueError, match="must not alias"):
        SliceState(_anchor(), anchor, anchor)


def test_multiround_cumulative_anchor_trust_rejects_second_step():
    state = _state()
    x = torch.eye(4)
    y_float = torch.tensor([[2.0], [0.0], [0.0], [0.0]])
    fp_weight = torch.tensor([[4.0, 0.0, 0.0, 0.0]])
    first = _single_code_trial(state, step=0.6)
    first_receipt = run_transactional_round(
        state,
        first,
        x=x,
        y_float=y_float,
        fp_weight=fp_weight,
        terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        limits=TrustRegionLimits(0.25, 0.25, 1.0, 1.0),
        radius_policy=RadiusPolicy(accept_threshold=0.05),
        true_terminal_risk=lambda _: 0.9,
        true_terminal_start=1.0,
    )
    assert first_receipt.success

    second = _single_code_trial(state, step=0.6)
    second_receipt = run_transactional_round(
        state,
        second,
        x=x,
        y_float=y_float,
        fp_weight=fp_weight,
        terminal_weight_grad=torch.tensor([[-1.0, 0.0, 0.0, 0.0]]),
        limits=TrustRegionLimits(0.25, 0.0, 1.0, 1.0),
        radius_policy=RadiusPolicy(accept_threshold=0.05),
        true_terminal_risk=lambda _: 0.8,
        true_terminal_start=0.9,
    )
    assert second_receipt.kind is TrialKind.REJECT
    assert second_receipt.reason == "anchor_code_flip_exceeded"
    assert second_receipt.trust is not None
    assert second_receipt.trust.anchor_code_flip_count == 1


def test_nan_shape_range_and_group_failures_are_rejected():
    with pytest.raises(ValueError, match="outside"):
        AnchorW3(torch.tensor([[8]]), torch.ones(1, 1), torch.zeros(1, 1), group_size=1)
    with pytest.raises(ValueError, match="NaN"):
        AnchorW3(torch.tensor([[0]]), torch.tensor([[float("nan")]]), torch.zeros(1, 1), group_size=1)
    with pytest.raises(ValueError, match="divisible"):
        AnchorW3(torch.tensor([[0, 1, 2]]), torch.ones(1, 1), torch.zeros(1, 1), group_size=2)
    with pytest.raises(ValueError, match="shape"):
        materialize_w3_slice(_anchor(), torch.zeros(1, 1), torch.zeros_like(_anchor().scales))
    with pytest.raises(ValueError, match="positive"):
        closed_form_two_objective_mgda(torch.ones(1), torch.ones(1), torch.zeros(1))


def _v10_metric() -> ArrowheadPullbackMetric:
    return ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.tensor([[[0.10, 0.05], [0.20, -0.10]]]),
        a=torch.tensor([[2.0, 1.0]]),
        group_size=2,
    )


def test_v10_scale_topk_is_analytic_stable_and_budgeted():
    state = _state()
    metric = _v10_metric()
    # Equal signed scale targets make group 0 cheaper because its scale
    # curvature a is larger in the pure quadratic improvement term;
    # the assertion is checked through the independently recomputed full objective.
    direction = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.20, 0.20])
    trial = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert trial.selected_scale_group_indices == (0,)
    assert trial.selected_code_indices == ()
    assert trial.zero_objective is not None and trial.trial_objective is not None
    assert trial.trial_objective < trial.zero_objective
    assert trial.trial_objective == pytest.approx(
        arrowhead_quadratic_objective(metric, trial.qparam_direction, trial.continuous_target_step)
    )


def test_v10_fixed_scale_support_code_topb_and_ties_are_stable():
    state = _state()
    metric = ArrowheadPullbackMetric(
        d=torch.ones(1, 2, 2),
        c=torch.zeros(1, 2, 2),
        a=torch.ones(1, 2),
        group_size=2,
    )
    direction = torch.tensor([1.2, 1.2, 0.2, 0.2, 0.0, 0.0])
    trial = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        metric=metric,
        max_code_flips=1,
        max_flip_fraction=1.0,
        max_scale_groups=0,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert trial.selected_code_indices == (0,)
    assert trial.selected_code_directions == (1,)
    assert trial.touched_code_budget_boundary
    assert torch.equal(trial.materialized.codes, torch.tensor([[4, 3, 3, 3]]))


def test_v10_negative_fp16_scale_cast_preserves_signed_storage_exactly():
    anchor = AnchorW3(
        codes=torch.tensor([[3, 3, 3, 3]], dtype=torch.int64),
        scales=torch.tensor([[-1.0, 2.0]], dtype=torch.float16),
        qzeros=torch.full((1, 2), 3, dtype=torch.int64),
        group_size=2,
        deployment_dtype=torch.float16,
    )
    current = anchor.materialize_anchor()
    state = SliceState(anchor, current, _clone(current))
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    direction = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.4, -0.3])
    trial = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(anchor, direction),
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=2,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=0.25,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    expected = (state.current.scales.float() * torch.exp(torch.tensor([[0.25, -0.25]]))).to(torch.float16)
    assert trial.materialized.scales.dtype is torch.float16
    assert torch.equal(trial.materialized.scales, expected)
    assert torch.equal(torch.sign(trial.materialized.scales.float()), torch.sign(anchor.scales.float()))


def test_v10_k_zero_and_k_all_scale_boundaries():
    state = _state()
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    scale_only = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.3, 0.3])
    fallback = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, scale_only),
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=0,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert fallback.is_fallback

    all_scales = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, scale_only),
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=10,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    assert all_scales.selected_scale_group_indices == (0, 1)
    assert all_scales.touched_scale_budget_boundary is True


def test_v10_certificate_rejects_scale_budget_cost_u_and_objective_tamper():
    state = _state()
    metric = _v10_metric()
    direction = torch.tensor([1.2, 0.0, 0.0, 0.0, 0.2, 0.2])
    trial = build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, direction),
        metric=metric,
        max_code_flips=1,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )
    validate_trial_certificate(state, trial, current_hash=state.current_hash())
    for kwargs in (
        {"selected_scale_group_indices": (1,) if trial.selected_scale_group_indices != (1,) else (0,)},
        {"realized_scale_step": trial.realized_scale_step + 0.01},
        {"scale_costs": trial.scale_costs + 0.01},
        {"max_scale_groups": 2},
        {"zero_objective": float(trial.zero_objective or 0.0) + 0.01},
        {"trial_objective": float(trial.trial_objective or 0.0) + 0.01},
    ):
        with pytest.raises(ValueError, match="metadata|certificate"):
            validate_trial_certificate(state, dataclasses.replace(trial, **kwargs), current_hash=state.current_hash())


def test_v10_pipeline_builds_single_certified_trial():
    state = _state()
    trial = build_pcqr_v10_pipeline_trial(
        state,
        x=torch.eye(4),
        y_float=torch.tensor([[1.0], [0.2], [0.1], [0.0]]),
        terminal_weight_grad=torch.tensor([[0.0, -1.0, 0.0, 0.0]]),
        max_code_flips=1,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=0.1,
        scale_alpha=1.0,
        damping=0.25,
    )
    assert trial.source_current_hash == state.current_hash()
    assert trial.trial_hash == state.full_hash(trial.materialized)
    validate_trial_certificate(state, trial, current_hash=state.current_hash())


def test_v101_normalized_mgda_is_positive_rescaling_invariant_and_raw_is_not():
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    g_r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    g_t = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    base = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric, rel_norm_eps=0.0)
    scaled = scale_invariant_two_objective_mgda_metric(1e6 * g_r, 1e-3 * g_t, metric, rel_norm_eps=0.0)
    assert base.accepted and scaled.accepted
    assert base.normalization_mode == "scale_invariant_dual_norm"
    assert torch.allclose(base.direction, scaled.direction, atol=1e-6, rtol=1e-6)
    assert base.lambd == pytest.approx(scaled.lambd, abs=1e-6)

    raw = two_objective_mgda_metric(g_r, g_t, metric)
    raw_scaled = two_objective_mgda_metric(1e6 * g_r, 1e-3 * g_t, metric)
    assert raw.accepted
    assert (not raw_scaled.accepted) or (not torch.allclose(raw.direction, raw_scaled.direction, atol=1e-3, rtol=1e-3))


def test_v101_tiny_and_one_active_rules_are_conservative():
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    zeros = torch.zeros(6)
    inactive = scale_invariant_two_objective_mgda_metric(zeros, zeros, metric)
    assert not inactive.accepted
    assert inactive.reason == "scale_invariant_both_inactive_zero"

    active_t = scale_invariant_two_objective_mgda_metric(zeros, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), metric)
    assert active_t.accepted
    assert active_t.reason == "scale_invariant_one_active_t"
    assert active_t.active_t and not active_t.active_r

    unsafe_inactive = scale_invariant_two_objective_mgda_metric(
        torch.tensor([-0.4, 0.0, 0.0, 0.0, 0.0, 0.0]),
        torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        metric,
        rel_norm_eps=0.5,
    )
    assert not unsafe_inactive.accepted
    assert unsafe_inactive.reason == "scale_invariant_inactive_r_would_increase"


def test_v102_single_active_and_dual_active_invariance_across_large_positive_rescaling():
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    tiny = torch.zeros(6)
    active = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    single = scale_invariant_two_objective_mgda_metric(active, tiny, metric)
    single_scaled = scale_invariant_two_objective_mgda_metric(1e8 * active, tiny, metric)
    assert single.accepted and single_scaled.accepted
    assert single.reason == "scale_invariant_one_active_r"
    assert torch.allclose(single.direction, single_scaled.direction, atol=1e-6, rtol=1e-6)

    g_r = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    g_t = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    dual = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric)
    dual_scaled = scale_invariant_two_objective_mgda_metric(1e8 * g_r, 1e-8 * g_t, metric)
    assert dual.accepted and dual_scaled.accepted
    assert dual_scaled.active_r and dual_scaled.active_t
    assert torch.allclose(dual.direction, dual_scaled.direction, atol=1e-6, rtol=1e-6)


def test_v102_positive_rescaling_does_not_make_other_active_target_inactive():
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    g_r = torch.tensor([1e-9, 0.0, 0.0, 0.0, 0.0, 0.0])
    g_t = torch.tensor([0.0, 1e8, 0.0, 0.0, 0.0, 0.0])
    result = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric)
    assert result.dual_norm_floor == pytest.approx(1e-12)
    assert result.active_r and result.active_t


def test_v101_continuous_terminal_delta_uses_clipped_target_not_unclipped_direction():
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    mgda = _mgda_for_direction(_anchor(), torch.tensor([0.0, 0.0, 0.0, 0.0, 10.0, 0.0]))
    state = _state()
    trial = build_bicardinality_hard_proposal(
        state,
        mgda,
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=0.1,
        scale_alpha=1.0,
        continuous_terminal_delta=0.0,
    )
    raw_terminal_grad = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    new_delta = continuous_terminal_delta_from_target(raw_terminal_grad, trial.continuous_target_step)
    old_unclipped = float(torch.sum(raw_terminal_grad * mgda.direction).item())
    assert new_delta == pytest.approx(0.2)
    assert old_unclipped == pytest.approx(20.0)
    assert new_delta != pytest.approx(old_unclipped)


def test_v102_pipeline_uses_normalized_mgda_and_certificate_rejects_direction_combined_and_delta_tamper():
    state = _state()
    trial = build_pcqr_v102_pipeline_trial(
        state,
        x=torch.eye(4),
        y_float=torch.tensor([[1.0], [0.2], [0.1], [0.0]]),
        terminal_weight_grad=torch.tensor([[0.0, -1.0, 0.0, 0.0]]),
        max_code_flips=1,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=0.1,
        scale_alpha=1.0,
        damping=0.25,
    )
    assert trial.mgda is not None
    assert trial.mgda.normalization_mode == "scale_invariant_dual_norm"
    assert trial.mgda.dual_norm_floor == pytest.approx(1e-12)
    validate_trial_certificate(state, trial, current_hash=state.current_hash())
    tampered_mgda = dataclasses.replace(trial.mgda, dual_norm_r=trial.mgda.dual_norm_r + 1.0)
    with pytest.raises(ValueError, match="certificate"):
        validate_trial_certificate(state, dataclasses.replace(trial, mgda=tampered_mgda), current_hash=state.current_hash())
    tampered_direction = dataclasses.replace(trial.mgda, direction=trial.mgda.direction + 0.01)
    with pytest.raises(ValueError, match="certificate"):
        validate_trial_certificate(state, dataclasses.replace(trial, mgda=tampered_direction), current_hash=state.current_hash())
    tampered_combined = dataclasses.replace(trial.mgda, combined_gradient=trial.mgda.combined_gradient + 0.01)
    with pytest.raises(ValueError, match="certificate"):
        validate_trial_certificate(state, dataclasses.replace(trial, mgda=tampered_combined), current_hash=state.current_hash())
    with pytest.raises(ValueError, match="certificate"):
        validate_trial_certificate(
            state,
            dataclasses.replace(trial, continuous_terminal_delta=trial.continuous_terminal_delta + 0.01),
            current_hash=state.current_hash(),
        )


def test_v102_pipeline_clipped_target_matches_builder_certificate_delta():
    state = _state()
    x = torch.eye(4)
    y_float = torch.tensor([[1.0], [0.2], [0.1], [0.0]])
    terminal_weight_grad = torch.tensor([[0.0, -1.0, 0.0, 0.0]])
    metric = group_arrowhead_pullback_metric(state.anchor_spec, state.current, x, damping=0.25)
    g_r = reconstruction_gradients(state.anchor_spec, state.current, x, y_float)
    g_t = terminal_weight_gradients(state.anchor_spec, state.current, terminal_weight_grad)
    mgda = scale_invariant_two_objective_mgda_metric(g_r, g_t, metric)
    assert mgda.accepted
    expected_target = bicardinality_clipped_target_step(
        metric,
        mgda,
        scale_alpha=1.0,
        trust_radius=state.trust_radius,
        max_abs_log_scale_step=0.01,
    )
    trial = build_pcqr_v102_pipeline_trial(
        state,
        x=x,
        y_float=y_float,
        terminal_weight_grad=terminal_weight_grad,
        max_code_flips=1,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=0.01,
        scale_alpha=1.0,
        damping=0.25,
    )
    assert torch.equal(trial.continuous_target_step, expected_target)
    assert trial.continuous_terminal_delta == pytest.approx(continuous_terminal_delta_from_target(g_t, expected_target))
    validate_trial_certificate(state, trial, current_hash=state.current_hash())


def _scale_only_trial(state: SliceState) -> ProximalTrial:
    metric = ArrowheadPullbackMetric(torch.ones(1, 2, 2), torch.zeros(1, 2, 2), torch.ones(1, 2), 2)
    return build_bicardinality_hard_proposal(
        state,
        _mgda_for_direction(state.anchor_spec, torch.tensor([0.0, 0.0, 0.0, 0.0, 0.3, 0.0])),
        metric=metric,
        max_code_flips=0,
        max_flip_fraction=1.0,
        max_scale_groups=1,
        max_scale_fraction=1.0,
        max_abs_log_scale_step=1.0,
        scale_alpha=1.0,
        continuous_terminal_delta=-1.0,
    )


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_step_scale_groups=0), "step_scale_group_count_exceeded"),
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_step_scale_fraction=0.0), "step_scale_fraction_exceeded"),
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_anchor_scale_groups=0), "anchor_scale_group_count_exceeded"),
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_anchor_scale_fraction=0.0), "anchor_scale_fraction_exceeded"),
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_step_abs_log_scale_drift=0.01), "step_scale_drift_exceeded"),
        (TrustRegionLimits(1.0, 1.0, 1e9, 1e9, max_anchor_abs_log_scale_drift=0.01), "anchor_scale_drift_exceeded"),
    ],
)
def test_v101_scale_trust_contract_rejects_before_replay(limits: TrustRegionLimits, reason: str):
    state = _state()
    trial = _scale_only_trial(state)
    receipt = _run_round(state, trial, limits=limits)
    assert receipt.kind is TrialKind.REJECT
    assert receipt.reason == reason
    assert receipt.true_terminal_calls == 0
    assert receipt.trust is not None
    assert receipt.trust.step_changed_scale_count == 1
    assert receipt.trust.anchor_changed_scale_count == 1
    assert receipt.trust.step_max_abs_log_scale_drift > 0.01


def test_transaction_hard_rejects_failed_bias_audit_gate():
    state = _state()
    trial = _single_code_trial(state)
    bogus_target = torch.full_like(trial.continuous_target_step, float("nan"))
    projected = qparam_step_from_current_to_trial(state.anchor_spec, state.current, trial.materialized)
    cert = trial_certificate_hash(
        materialized_hash=state.full_hash(trial.materialized),
        source_current_hash=state.current_hash(),
        continuous_target_step=bogus_target,
        projected_qparam_step=projected,
        selected_code_indices=trial.selected_code_indices,
        selected_code_directions=trial.selected_code_directions,
        max_code_flips=trial.max_code_flips,
        max_flip_fraction=trial.max_flip_fraction,
        touched_code_budget_boundary=trial.touched_code_budget_boundary,
        radius_at_build=trial.radius_at_build,
        effective_alpha=trial.effective_alpha,
        alpha=trial.alpha,
        mgda=trial.mgda,
        builder_config=trial.builder_config,
        continuous_terminal_delta=trial.continuous_terminal_delta,
    )
    bogus = dataclasses.replace(trial, continuous_target_step=bogus_target, qparam_direction=projected, certificate_hash=cert)
    receipt = _run_round(state, bogus)
    assert receipt.kind is TrialKind.REJECT
    assert receipt.reason == "hard_bias_element_bound_rejected"
