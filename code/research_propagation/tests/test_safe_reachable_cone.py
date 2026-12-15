import dataclasses

import numpy as np
import pytest
import torch

from research_propagation.safe_reachable_cone import (
    safe_reachable_descent_cone_score,
    solve_safe_reachable_cone,
)


def test_safe_reachable_cone_finds_safe_improving_mixture():
    result = solve_safe_reachable_cone(
        gains=np.array(
            [
                [2.0, 0.0],
                [0.0, 2.0],
            ]
        ),
        starting_deltas=np.array([0.6, 0.6]),
        margin=0.0,
        uncertainty_scale=0.0,
    )

    assert result.feasible
    assert result.solver_success
    assert result.solver_status == "optimal"
    assert result.weights == pytest.approx((0.5, 0.5), abs=1e-6)
    assert result.segment_gains == pytest.approx((1.0, 1.0), abs=1e-6)
    assert np.asarray(result.segment_direction_gains) == pytest.approx(np.array([[2.0, 0.0], [0.0, 2.0]]))
    assert result.constraint_residuals == pytest.approx((-0.4, -0.4), abs=1e-6)
    assert result.mean_gain == pytest.approx(1.0, abs=1e-6)
    assert result.standard_error == pytest.approx(0.0)
    assert result.score == pytest.approx(1.0, abs=1e-6)
    assert result.mass_residual == pytest.approx(0.0, abs=1e-6)


def test_safe_reachable_cone_reports_infeasible_constraints():
    result = solve_safe_reachable_cone(
        gains=np.array(
            [
                [0.2, 0.0],
                [0.0, 0.2],
            ]
        ),
        starting_deltas=np.array([0.8, 0.8]),
        margin=0.0,
        uncertainty_scale=0.0,
    )

    assert not result.feasible
    assert result.solver_success
    assert result.solver_status == "lp_infeasible"
    assert max(result.constraint_residuals) > 0.0
    assert sum(result.weights) <= 1.0 + 1e-9


def test_safe_reachable_cone_keeps_noop_when_already_safe_and_no_positive_gain():
    result = solve_safe_reachable_cone(
        gains=np.array(
            [
                [-1.0, -0.5],
                [-2.0, -0.25],
            ]
        ),
        starting_deltas=np.array([-0.1, -0.2]),
        margin=0.0,
    )

    assert result.feasible
    assert result.solver_success
    assert result.solver_status == "noop_feasible"
    assert result.score == pytest.approx(0.0)
    assert result.mean_gain == pytest.approx(0.0)
    assert result.standard_error == pytest.approx(0.0)
    assert result.weights == pytest.approx((0.0, 0.0))
    assert all(residual <= 0.0 for residual in result.constraint_residuals)


def test_safe_reachable_cone_rejects_invalid_shapes_and_nonfinite_inputs():
    with pytest.raises(ValueError, match="two-dimensional"):
        solve_safe_reachable_cone(gains=np.ones(2), starting_deltas=np.zeros(2))

    with pytest.raises(ValueError, match="length"):
        solve_safe_reachable_cone(gains=np.ones((2, 2)), starting_deltas=np.zeros(3))

    with pytest.raises(ValueError, match="finite"):
        solve_safe_reachable_cone(gains=np.array([[1.0, np.nan]]), starting_deltas=np.zeros(1))

    with pytest.raises(ValueError, match="finite"):
        solve_safe_reachable_cone(gains=np.ones((1, 1)), starting_deltas=np.array([np.inf]))

    with pytest.raises(ValueError, match="uncertainty_scale"):
        solve_safe_reachable_cone(gains=np.ones((1, 1)), starting_deltas=np.zeros(1), uncertainty_scale=-1.0)

    with pytest.raises(ValueError, match="update_budget"):
        solve_safe_reachable_cone(gains=np.ones((1, 1)), starting_deltas=np.zeros(1), update_budget=1.1)


def test_safe_reachable_cone_result_is_deterministic_and_immutable():
    kwargs = dict(
        gains=np.array(
            [
                [3.0, 1.0, -0.5],
                [1.0, 3.0, -0.5],
                [2.0, 2.0, -0.5],
            ]
        ),
        starting_deltas=np.array([0.4, 0.4, 0.4]),
        margin=0.0,
        uncertainty_scale=0.5,
    )

    first = solve_safe_reachable_cone(**kwargs)
    second = solve_safe_reachable_cone(**kwargs)

    assert first == second
    assert first.feasible
    assert first.solver_success
    assert first.weights == pytest.approx(second.weights)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.score = 1.0


def test_safe_reachable_descent_cone_score_builds_auditable_direction_gains():
    result = safe_reachable_descent_cone_score(
        consumer_gradients=[
            [torch.tensor([2.0, 0.0])],
            [torch.tensor([0.0, 2.0])],
        ],
        reconstruction_gradients=[
            [torch.tensor([1.0, 0.0])],
            [torch.tensor([0.0, 1.0])],
        ],
        radii=[1.0],
        base_loss_deltas=[0.25, 0.25],
        margin=0.0,
        update_budget=0.5,
        uncertainty_scale=0.0,
    )

    assert result.feasible
    assert result.solver_success
    assert np.asarray(result.segment_direction_gains) == pytest.approx(np.array([[2.0, 0.0], [0.0, 2.0]]))
    assert result.weights == pytest.approx((0.25, 0.25), abs=1e-6)
    assert result.segment_gains == pytest.approx((0.5, 0.5), abs=1e-6)
    assert result.constraint_residuals == pytest.approx((-0.25, -0.25), abs=1e-6)


def test_safe_reachable_descent_cone_score_rejects_invalid_gradients():
    with pytest.raises(ValueError, match="shape mismatch"):
        safe_reachable_descent_cone_score(
            consumer_gradients=[[torch.ones(2)]],
            reconstruction_gradients=[[torch.ones(3)]],
            radii=[1.0],
            base_loss_deltas=[0.0],
        )

    with pytest.raises(ValueError, match="non-finite"):
        safe_reachable_descent_cone_score(
            consumer_gradients=[[torch.tensor([float("nan")])]],
            reconstruction_gradients=[[torch.ones(1)]],
            radii=[1.0],
            base_loss_deltas=[0.0],
        )


def test_safe_reachable_cone_handles_solver_failure_with_noop_fallback(monkeypatch):
    import scipy.optimize

    def raise_solver_error(*args, **kwargs):
        raise RuntimeError("forced solver failure")

    monkeypatch.setattr(scipy.optimize, "minimize", raise_solver_error)

    result = solve_safe_reachable_cone(
        gains=np.array([[1.0], [1.0]]),
        starting_deltas=np.array([-0.1, -0.1]),
        margin=0.0,
    )

    assert result.feasible
    assert not result.solver_success
    assert result.solver_status == "optimization_failed_noop_fallback"
    assert result.weights == pytest.approx((0.0,))
    assert result.score == pytest.approx(0.0)


def test_safe_reachable_cone_reports_lp_failure_separately(monkeypatch):
    import scipy.optimize

    def raise_lp_error(*args, **kwargs):
        raise RuntimeError("forced lp failure")

    monkeypatch.setattr(scipy.optimize, "linprog", raise_lp_error)

    result = solve_safe_reachable_cone(
        gains=np.array([[1.0], [1.0]]),
        starting_deltas=np.array([0.5, 0.5]),
        margin=0.0,
    )

    assert not result.feasible
    assert not result.solver_success
    assert result.solver_status == "lp_solver_failure"
