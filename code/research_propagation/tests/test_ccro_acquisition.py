from __future__ import annotations

import pytest

from research_propagation.ccro_acquisition import reachable_objective_certificate


def test_noop_is_selected_when_initialization_already_satisfies_every_constraint() -> None:
    result = reachable_objective_certificate(
        base_changes=[-0.2, -0.1],
        objective_gains=[[1.0, 0.0], [0.0, 1.0]],
    )

    assert result.feasible
    assert result.solver_success
    assert result.minimum_update_mass == 0.0
    assert result.direction_weights == pytest.approx((0.0, 0.0))


def test_shared_mixture_can_satisfy_two_objectives() -> None:
    result = reachable_objective_certificate(
        base_changes=[0.2, 0.3],
        objective_gains=[[1.0, 0.0], [0.0, 1.0]],
    )

    assert result.feasible
    assert result.minimum_update_mass == pytest.approx(0.5)
    assert result.direction_weights == pytest.approx((0.2, 0.3))
    assert max(result.predicted_constraint_changes) <= 1e-9


def test_conflicting_objective_rays_are_infeasible() -> None:
    result = reachable_objective_certificate(
        base_changes=[0.1, 0.1],
        objective_gains=[[1.0, -1.0], [-1.0, 1.0]],
    )

    assert not result.feasible
    assert result.solver_success
    assert result.minimum_update_mass is None


def test_mass_budget_can_reject_an_otherwise_reachable_solution() -> None:
    result = reachable_objective_certificate(
        base_changes=[0.8],
        objective_gains=[[1.0]],
        update_mass_budget=0.5,
    )

    assert not result.feasible
    assert result.solver_success


def test_allowed_changes_define_objective_specific_tolerance() -> None:
    result = reachable_objective_certificate(
        base_changes=[0.2, 0.3],
        objective_gains=[[1.0], [1.0]],
        allowed_changes=[0.0, 0.15],
    )

    assert result.feasible
    assert result.minimum_update_mass == pytest.approx(0.2)


def test_nonfinite_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        reachable_objective_certificate([float("nan")], [[1.0]])
