from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from consumer_projection import (  # noqa: E402
    _sample_symmetric_quantizer,
    enforce_quantizer_trust_region,
    is_terminal_block,
    project_consumer_gradient,
    project_parameter_gradients,
    project_symmetric_code_flip_budget,
    project_symmetric_dual_certificate_budget,
    project_symmetric_qdq_displacement_budget,
    project_symmetric_risk_credit_budget,
    resolve_layer_trust_bounds,
    value_preserving_parameter_surrogate,
    value_preserving_surrogate,
)


def test_terminal_block_matches_single_or_window_endpoint():
    assert is_terminal_block("model.layers.35", "model.layers.35")
    assert is_terminal_block("model.layers.34,model.layers.35", "model.layers.35")
    assert not is_terminal_block("model.layers.34", "model.layers.35")
    assert not is_terminal_block(None, "model.layers.35")


def test_conflicting_gradient_is_projected_to_constraint_halfspace():
    result = project_consumer_gradient(
        torch.tensor([-2.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        anchor_strength=0.0,
    )
    assert result.projected
    assert torch.dot(result.gradient, torch.tensor([1.0, 0.0])).item() >= -1e-7


def test_anchor_makes_constraint_strictly_descend():
    constraint = torch.tensor([1.0, 0.0])
    result = project_consumer_gradient(
        torch.tensor([-2.0, 1.0]),
        constraint,
        anchor_strength=0.1,
    )
    assert torch.dot(result.gradient, constraint).item() == pytest.approx(0.1)


def test_projection_changes_sign_pattern_that_scalar_weight_cannot_fix():
    primary = torch.tensor([-10.0, 1.0])
    constraint = torch.tensor([1.0, 0.0])
    naive = primary + 0.1 * constraint
    projected = project_consumer_gradient(
        primary,
        constraint,
        anchor_strength=0.1,
        max_primary_ratio=100.0,
    ).gradient
    assert torch.sign(naive[0]).item() == -1
    assert torch.sign(projected[0]).item() == 1


def test_primary_norm_is_clipped_relative_to_constraint():
    result = project_consumer_gradient(
        torch.tensor([0.0, 100.0]),
        torch.tensor([1.0, 0.0]),
        anchor_strength=0.0,
        max_primary_ratio=2.0,
    )
    assert result.gradient.norm().item() == pytest.approx(2.0)
    assert result.primary_to_constraint_norm == pytest.approx(2.0)


def test_value_preserving_surrogate_has_requested_value_and_gradient():
    output = torch.tensor([1.0, 2.0], requires_grad=True)
    value = torch.tensor(7.0)
    target = torch.tensor([-3.0, 4.0])
    loss = value_preserving_surrogate(output, value, target)
    assert loss.item() == pytest.approx(7.0)
    loss.backward()
    assert torch.allclose(output.grad, target)


def test_quantizer_trust_region_clamps_rounding_and_scale_parameters():
    rounding = [torch.tensor([-1.0, -0.2, 0.7])]
    scales = [torch.tensor([0.1, 0.8, 1.2])]
    enforce_quantizer_trust_region(
        rounding,
        scales,
        rounding_radius=0.5,
        min_scale=0.5,
        max_scale=1.0,
    )
    assert torch.allclose(rounding[0], torch.tensor([-0.5, -0.2, 0.5]))
    assert torch.allclose(scales[0], torch.tensor([0.5, 0.8, 1.0]))


@pytest.mark.parametrize(
    ("rounding_radius", "min_scale", "max_scale"),
    [(0.0, 0.5, 1.0), (0.6, 0.5, 1.0), (0.5, 0.0, 1.0), (0.5, 1.1, 1.0)],
)
def test_quantizer_trust_region_rejects_invalid_bounds(rounding_radius, min_scale, max_scale):
    with pytest.raises(ValueError):
        enforce_quantizer_trust_region(
            [], [], rounding_radius=rounding_radius, min_scale=min_scale, max_scale=max_scale
        )


def test_code_flip_projection_returns_to_rtn_anchor_when_budget_is_zero():
    weight = torch.full((1, 4), 0.49)
    rounding = torch.full((1, 4), 0.6)
    scale = torch.ones(1)
    result = project_symmetric_code_flip_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_flip_rate=0.0,
        sample_count=4,
        grid_steps=16,
    )
    assert result.projected
    assert result.candidate_flip_rate == pytest.approx(1.0)
    assert result.projected_flip_rate == pytest.approx(0.0)
    assert result.alpha == pytest.approx(0.0)
    assert torch.count_nonzero(rounding) == 0
    assert torch.allclose(scale, torch.ones_like(scale))


def test_code_flip_projection_preserves_feasible_candidate():
    weight = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    rounding = torch.full_like(weight, 0.05)
    scale = torch.ones(1)
    rounding_before = rounding.clone()
    result = project_symmetric_code_flip_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_flip_rate=0.25,
        sample_count=4,
    )
    assert not result.projected
    assert result.alpha == pytest.approx(1.0)
    assert result.candidate_flip_rate == pytest.approx(0.0)
    assert torch.equal(rounding, rounding_before)


def test_code_flip_projection_supports_per_group_initial_scales():
    weight = torch.tensor([[0.49, 0.49], [0.98, 0.98]])
    rounding = torch.full_like(weight, 0.6)
    scale = torch.ones(2)
    result = project_symmetric_code_flip_budget(
        weight,
        rounding,
        scale,
        init_scale=torch.tensor([1.0, 2.0]),
        bits=3,
        max_flip_rate=0.5,
        sample_count=4,
        grid_steps=8,
    )
    assert result.sampled_codes == 4
    assert result.projected_flip_rate <= 0.5


@pytest.mark.parametrize(
    ("budget", "sample_count", "grid_steps"),
    [(-0.1, 4, 8), (1.1, 4, 8), (0.1, 0, 8), (0.1, 4, 0)],
)
def test_code_flip_projection_rejects_invalid_controls(budget, sample_count, grid_steps):
    with pytest.raises(ValueError):
        project_symmetric_code_flip_budget(
            torch.ones(1, 4),
            torch.zeros(1, 4),
            torch.ones(1),
            init_scale=1.0,
            bits=2,
            max_flip_rate=budget,
            sample_count=sample_count,
            grid_steps=grid_steps,
        )


def test_qdq_projection_detects_scale_transport_without_code_flip():
    weight = torch.full((1, 4), 0.9)
    rounding = torch.zeros_like(weight)
    scale = torch.full((1,), 0.8)
    result = project_symmetric_qdq_displacement_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=1.0,
        sample_count=4,
        grid_steps=16,
    )
    assert result.projected
    assert result.candidate_ratio == pytest.approx(4.0)
    assert result.projected_ratio <= 1.0 + 1e-6
    assert result.alpha == pytest.approx(0.5)
    assert torch.allclose(scale, torch.full_like(scale, 0.9))


def test_qdq_projection_preserves_candidate_inside_deployment_budget():
    weight = torch.full((1, 4), 0.9)
    rounding = torch.zeros_like(weight)
    scale = torch.full((1,), 0.95)
    before = scale.clone()
    result = project_symmetric_qdq_displacement_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=1.0,
        sample_count=4,
        grid_steps=16,
    )
    assert not result.projected
    assert result.candidate_ratio == pytest.approx(0.25)
    assert torch.equal(scale, before)


def test_risk_credit_allows_large_move_that_improves_reconstruction():
    weight = torch.full((1, 4), 0.9)
    rounding = torch.zeros_like(weight)
    scale = torch.full((1,), 0.9)
    result = project_symmetric_risk_credit_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_excess_ratio=0.0,
        credit_rate=1.0,
        sample_count=4,
    )
    assert not result.projected
    assert result.candidate_excess_ratio < 0.0
    assert result.candidate_credit_ratio > 0.0
    assert result.candidate_debit_ratio == pytest.approx(0.0)


def test_risk_credit_projects_unfunded_reconstruction_degradation():
    weight = torch.full((1, 4), 0.9)
    rounding = torch.zeros_like(weight)
    scale = torch.full((1,), 0.7)
    result = project_symmetric_risk_credit_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_excess_ratio=0.0,
        credit_rate=1.0,
        sample_count=4,
        grid_steps=16,
    )
    assert result.projected
    assert result.candidate_excess_ratio > 0.0
    assert result.projected_excess_ratio <= 1e-6
    assert result.alpha < 1.0
    assert torch.all(scale > 0.7)


def test_risk_credit_rate_controls_cross_weight_compensation():
    weight = torch.tensor([[0.9, 0.6]])
    rounding = torch.zeros_like(weight)
    full_credit_scale = torch.full((1,), 0.8)
    no_credit_scale = full_credit_scale.clone()
    kwargs = dict(
        init_scale=1.0,
        bits=2,
        max_excess_ratio=0.0,
        sample_count=2,
        grid_steps=16,
    )
    full_credit = project_symmetric_risk_credit_budget(
        weight, rounding.clone(), full_credit_scale, credit_rate=1.0, **kwargs
    )
    no_credit = project_symmetric_risk_credit_budget(
        weight, rounding.clone(), no_credit_scale, credit_rate=0.0, **kwargs
    )
    assert full_credit.alpha >= no_credit.alpha


@pytest.mark.parametrize(
    ("budget", "credit_rate"),
    [(-0.1, 1.0), (0.0, -0.1), (0.0, 1.1)],
)
def test_risk_credit_rejects_invalid_controls(budget, credit_rate):
    with pytest.raises(ValueError):
        project_symmetric_risk_credit_budget(
            torch.ones(1, 4),
            torch.zeros(1, 4),
            torch.ones(1),
            init_scale=1.0,
            bits=2,
            max_excess_ratio=budget,
            credit_rate=credit_rate,
        )


def test_dual_certificate_checks_both_constraints_at_returned_point():
    weight = torch.tensor([[0.9, 0.6, 0.49, 0.49]])
    rounding = torch.tensor([[0.0, 0.0, 0.6, 0.6]])
    scale = torch.full((1,), 0.75)
    result = project_symmetric_dual_certificate_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=0.5,
        max_excess_ratio=0.0,
        credit_rate=1.0,
        sample_count=4,
        grid_steps=32,
    )
    assert result.projected
    assert result.projected_displacement_ratio <= 0.5 + 1e-6
    assert result.projected_excess_ratio <= 1e-6
    assert 0.0 <= result.alpha < 1.0


def test_dual_certificate_preserves_jointly_feasible_candidate():
    weight = torch.full((1, 4), 0.9)
    rounding = torch.zeros_like(weight)
    scale = torch.full((1,), 0.95)
    before = scale.clone()
    result = project_symmetric_dual_certificate_budget(
        weight,
        rounding,
        scale,
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=1.0,
        max_excess_ratio=0.0,
        sample_count=4,
    )
    assert not result.projected
    assert result.alpha == pytest.approx(1.0)
    assert torch.equal(scale, before)


@pytest.mark.parametrize("budget", [-1.0, -0.01])
def test_qdq_projection_rejects_negative_budget(budget):
    with pytest.raises(ValueError):
        project_symmetric_qdq_displacement_budget(
            torch.ones(1, 4),
            torch.zeros(1, 4),
            torch.ones(1),
            init_scale=1.0,
            bits=2,
            max_displacement_ratio=budget,
        )


def test_qdq_projection_recovers_from_zero_candidate_scale():
    weight = torch.tensor([[0.25, -0.75, 1.25, -1.75]], dtype=torch.float32)
    rounding = torch.full_like(weight, 0.25)
    scale = torch.zeros(1, 1)

    result = project_symmetric_qdq_displacement_budget(
        weight,
        rounding,
        scale,
        init_scale=torch.tensor([[0.5]], dtype=torch.float32),
        bits=3,
        max_displacement_ratio=0.0,
        sample_count=4,
        grid_steps=16,
    )

    assert result.projected is True
    assert result.alpha == 0.0
    assert result.candidate_ratio == torch.finfo(torch.float32).max
    assert result.projected_ratio == 0.0
    torch.testing.assert_close(rounding, torch.zeros_like(rounding))
    torch.testing.assert_close(scale, torch.ones_like(scale))


def test_response_diagonal_qdq_metric_changes_projection_geometry():
    weight = torch.full((1, 4), 0.49)
    unweighted_rounding = torch.tensor([[0.6, 0.0, 0.0, 0.0]])
    weighted_rounding = unweighted_rounding.clone()
    scale = torch.ones(1)

    unweighted = project_symmetric_qdq_displacement_budget(
        weight,
        unweighted_rounding,
        scale.clone(),
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=0.5,
        sample_count=4,
        grid_steps=16,
    )
    weighted = project_symmetric_qdq_displacement_budget(
        weight,
        weighted_rounding,
        scale.clone(),
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=0.5,
        sample_count=4,
        grid_steps=16,
        importance=torch.tensor([[0.01, 1.0, 1.0, 1.0]]),
    )
    assert unweighted.projected
    assert not weighted.projected
    assert weighted.candidate_ratio < unweighted.candidate_ratio


def test_periodic_channel_importance_matches_expanded_metric():
    weight = torch.tensor([[0.49, 0.49, 0.49, 0.49], [0.49, 0.49, 0.49, 0.49]])
    rounding = torch.tensor(
        [[0.6, 0.0, 0.0, 0.0], [0.6, 0.0, 0.0, 0.0]]
    )
    channels = torch.tensor([0.01, 1.0, 2.0, 3.0])
    kwargs = dict(
        init_scale=1.0,
        bits=2,
        max_displacement_ratio=0.5,
        sample_count=8,
        grid_steps=16,
    )
    periodic = project_symmetric_qdq_displacement_budget(
        weight, rounding.clone(), torch.ones(2), importance=channels, **kwargs
    )
    expanded = project_symmetric_qdq_displacement_budget(
        weight,
        rounding.clone(),
        torch.ones(2),
        importance=channels.reshape(1, -1).expand_as(weight),
        **kwargs,
    )
    assert periodic == expanded


def test_hash_stratified_samples_do_not_alias_group_columns():
    weight = torch.arange(128 * 128, dtype=torch.float32).reshape(128, 128)
    first = _sample_symmetric_quantizer(
        weight,
        torch.zeros_like(weight),
        torch.ones(128),
        1.0,
        128,
    )[0]
    second = _sample_symmetric_quantizer(
        weight,
        torch.zeros_like(weight),
        torch.ones(128),
        1.0,
        128,
    )[0]
    assert torch.equal(first, second)
    assert torch.unique(torch.remainder(first.long(), 128)).numel() > 32


def test_parameter_projection_enforces_constraint_after_quantization_jacobian():
    result = project_parameter_gradients(
        (torch.tensor([-2.0]), torch.tensor([1.0])),
        (torch.tensor([1.0]), torch.tensor([0.0])),
        anchor_strength=0.0,
    )
    dot = sum(
        (lhs * rhs).sum()
        for lhs, rhs in zip(result.gradients, (torch.tensor([1.0]), torch.tensor([0.0])))
    )
    assert result.projected
    assert dot.item() >= -1e-7


def test_parameter_surrogate_assigns_exact_gradients():
    first = torch.tensor([1.0, 2.0], requires_grad=True)
    second = torch.tensor([3.0], requires_grad=True)
    target = (torch.tensor([-2.0, 4.0]), torch.tensor([5.0]))
    loss = value_preserving_parameter_surrogate(
        (first, second), torch.tensor(9.0), target
    )
    assert loss.item() == pytest.approx(9.0)
    loss.backward()
    assert torch.allclose(first.grad, target[0])
    assert torch.allclose(second.grad, target[1])


def test_parameter_anchor_is_scale_invariant_relative_to_primary_norm():
    primary = (torch.tensor([1e-3, 0.0]),)
    constraint = (torch.tensor([0.0, 10.0]),)
    result = project_parameter_gradients(
        primary,
        constraint,
        anchor_strength=0.1,
        max_primary_ratio=5.0,
    )
    anchor_component = result.gradients[0][1]
    assert anchor_component.item() == pytest.approx(1e-4)


def test_trust_bounds_tighten_smoothly_with_depth():
    first = resolve_layer_trust_bounds(
        "model.layers.0",
        "model.layers.35",
        rounding_radius=0.5,
        late_rounding_radius=0.25,
        min_scale=0.5,
        late_min_scale=0.75,
        max_scale=1.0,
        depth_power=2.0,
    )
    last = resolve_layer_trust_bounds(
        "model.layers.35",
        "model.layers.35",
        rounding_radius=0.5,
        late_rounding_radius=0.25,
        min_scale=0.5,
        late_min_scale=0.75,
        max_scale=1.0,
        depth_power=2.0,
    )
    assert first.rounding_radius == pytest.approx(0.5)
    assert first.min_scale == pytest.approx(0.5)
    assert last.rounding_radius == pytest.approx(0.25)
    assert last.min_scale == pytest.approx(0.75)
