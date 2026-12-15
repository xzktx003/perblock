import pytest
import torch

from research_propagation.lcg_acquisition import (
    reachable_descent_cone_score,
    single_ray_descent_score,
)
from research_propagation.probe_lcg_reachable_descent_cone import (
    _project_single_ray_parameter_delta,
)


def test_reachable_cone_score_rewards_stable_task_aligned_loq_descent():
    result = reachable_descent_cone_score(
        consumer_gradients=[[torch.tensor([2.0])], [torch.tensor([3.0])]],
        reconstruction_gradients=[[torch.tensor([1.0])], [torch.tensor([1.0])]],
        radii=[1.0],
    )
    assert result.mean_gain == pytest.approx(2.5)
    assert result.standard_error == pytest.approx(0.5)
    assert result.score == pytest.approx(2.0)
    assert result.cone_rank == 1
    assert sum(result.selected_direction_weights) == pytest.approx(1.0)


def test_reachable_cone_never_selects_a_reconstruction_ascent_direction():
    result = reachable_descent_cone_score(
        consumer_gradients=[[torch.tensor([-2.0])], [torch.tensor([-3.0])]],
        reconstruction_gradients=[[torch.tensor([1.0])], [torch.tensor([1.0])]],
        radii=[1.0],
    )
    assert result.score == 0.0
    assert result.selected_direction_weights == pytest.approx((0.0, 0.0))


def test_one_standard_error_penalty_rejects_segment_inconsistent_gain():
    result = reachable_descent_cone_score(
        consumer_gradients=[[torch.tensor([5.0])], [torch.tensor([-1.0])]],
        reconstruction_gradients=[[torch.tensor([1.0])], [torch.tensor([1.0])]],
        radii=[1.0],
    )
    assert result.score == 0.0


def test_one_step_mass_budget_scales_the_coordinate_radius_once():
    result = reachable_descent_cone_score(
        consumer_gradients=[
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([1.0, 0.0])],
        ],
        reconstruction_gradients=[
            [torch.tensor([2.0, 0.0])],
            [torch.tensor([2.0, 0.0])],
        ],
        radii=[0.5],
        update_budget=0.5,
    )
    assert result.mean_gain == pytest.approx(0.25)
    assert result.standard_error == pytest.approx(0.0)
    assert result.score == pytest.approx(0.25)
    assert sum(result.selected_direction_weights) == pytest.approx(0.5)


def test_cone_solver_combines_consistent_rays_and_stays_nonnegative():
    result = reachable_descent_cone_score(
        consumer_gradients=[
            [torch.tensor([3.0, 1.0])],
            [torch.tensor([1.0, 3.0])],
        ],
        reconstruction_gradients=[
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([0.0, 1.0])],
        ],
        radii=[1.0],
    )
    assert result.score == pytest.approx(2.0, rel=1e-5)
    assert all(weight >= -1e-10 for weight in result.selected_direction_weights)
    assert result.selected_direction_weights == pytest.approx((0.5, 0.5), rel=1e-4)


def test_task_and_reconstruction_probe_counts_can_differ():
    result = reachable_descent_cone_score(
        consumer_gradients=[[torch.tensor([3.0])], [torch.tensor([4.0])]],
        reconstruction_gradients=[
            [torch.tensor([1.0])],
            [torch.tensor([2.0])],
            [torch.tensor([3.0])],
        ],
        radii=[1.0],
    )
    assert result.score == pytest.approx(3.0)
    assert len(result.selected_direction_weights) == 3
    assert len(result.segment_gains) == 2


def test_reachable_cone_rejects_invalid_gradient_shapes_and_single_segment():
    with pytest.raises(ValueError, match="at least two"):
        reachable_descent_cone_score(
            consumer_gradients=[[torch.ones(1)]],
            reconstruction_gradients=[[torch.ones(1)]],
            radii=[0.1],
        )
    with pytest.raises(ValueError, match="shape mismatch"):
        reachable_descent_cone_score(
            consumer_gradients=[[torch.ones(2)], [torch.ones(2)]],
            reconstruction_gradients=[[torch.ones(3)], [torch.ones(3)]],
            radii=[0.1],
        )
    with pytest.raises(ValueError, match="update_budget"):
        reachable_descent_cone_score(
            consumer_gradients=[[torch.ones(1)], [torch.ones(1)]],
            reconstruction_gradients=[[torch.ones(1)], [torch.ones(1)]],
            radii=[0.1],
            update_budget=1.1,
        )


def test_single_ray_uses_projected_delta_base_delta_and_unbiased_se():
    result = single_ray_descent_score(
        consumer_gradients=[
            [torch.tensor([2.0, -3.0]), torch.tensor([-4.0])],
            [torch.tensor([1.0, -1.0]), torch.tensor([-2.0])],
            [torch.tensor([0.0, -2.0]), torch.tensor([-3.0])],
            [torch.tensor([3.0, 0.0]), torch.tensor([-1.0])],
        ],
        projected_parameter_deltas=[torch.tensor([-0.05, 0.05]), torch.tensor([0.1])],
        base_loss_deltas=[0.1, 0.2, -0.1, 0.0],
    )

    assert result.segment_gains == pytest.approx((0.55, 0.1, 0.5, 0.25))
    assert result.mean_gain == pytest.approx(0.35)
    assert result.standard_error == pytest.approx(0.1060660172)
    assert result.score == pytest.approx(0.2439339828)
    assert result.selected_direction_weights == pytest.approx((1.0,))
    assert result.cone_rank == 1
    assert result.cone_condition_number == pytest.approx(1.0)


def test_single_ray_zero_mean_reconstruction_gradient_is_noop():
    result = single_ray_descent_score(
        consumer_gradients=[
            [torch.tensor([2.0, -3.0])],
            [torch.tensor([1.0, -1.0])],
            [torch.tensor([0.0, -2.0])],
            [torch.tensor([3.0, 0.0])],
        ],
        projected_parameter_deltas=[torch.tensor([0.0, 0.0])],
        base_loss_deltas=[0.0, 0.0, 0.0, 0.0],
    )

    assert result.segment_gains == pytest.approx((0.0, 0.0, 0.0, 0.0))
    assert result.mean_gain == pytest.approx(0.0)
    assert result.standard_error == pytest.approx(0.0)
    assert result.score == pytest.approx(0.0)
    assert result.cone_rank == 0


def test_single_ray_rejects_nonfinite_base_delta_and_bad_radius():
    with pytest.raises(ValueError, match="base_loss_deltas"):
        single_ray_descent_score(
            consumer_gradients=[[torch.ones(1)], [torch.ones(1)]],
            projected_parameter_deltas=[torch.zeros(1)],
            base_loss_deltas=[0.0, float("nan")],
        )
    with pytest.raises(ValueError, match="non-finite projected parameter delta"):
        single_ray_descent_score(
            consumer_gradients=[[torch.ones(1)], [torch.ones(1)]],
            projected_parameter_deltas=[torch.tensor([float("inf")])],
            base_loss_deltas=[0.0, 0.0],
        )


def test_probe_single_ray_takes_mean_sign_step_projects_delta_and_restores(monkeypatch):
    block = torch.nn.Module()
    rounding = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    scale = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
    entries = [("layer.value", "rounding", rounding), ("layer.max_scale", "scale", scale)]
    reconstruction_rows = [
        (torch.tensor([1.0, -1.0]), torch.tensor([-1.0])),
        (torch.tensor([3.0, -2.0]), torch.tensor([-2.0])),
        (torch.tensor([0.5, -4.0]), torch.tensor([-3.0])),
        (torch.tensor([2.0, 0.0]), torch.tensor([-4.0])),
    ]

    def fake_project(received_block, *, ratio, sample_count, grid_steps):
        assert received_block is block
        assert torch.allclose(rounding.detach(), torch.tensor([-0.1, 0.1]))
        assert torch.allclose(scale.detach(), torch.tensor([0.1]))
        scale.mul_(0.5)
        return [{"projected": True, "projected_ratio": ratio}]

    monkeypatch.setattr(
        "research_propagation.probe_lcg_reachable_descent_cone.project_wrapped_block_qdq",
        fake_project,
    )
    deltas, qdq = _project_single_ray_parameter_delta(
        block,
        entries,
        reconstruction_rows,
        lr=0.1,
    )

    assert torch.allclose(deltas[0], torch.tensor([-0.1, 0.1]))
    assert torch.allclose(deltas[1], torch.tensor([0.05]))
    assert qdq == [{"projected": True, "projected_ratio": 0.10}]
    assert torch.allclose(rounding.detach(), torch.zeros(2))
    assert torch.allclose(scale.detach(), torch.zeros(1))
