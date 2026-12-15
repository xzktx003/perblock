from __future__ import annotations

import pytest
import torch

from research_propagation.pafc_acquisition import parent_acceptance_feasibility


def _row(*values: float) -> tuple[torch.Tensor, ...]:
    return (torch.tensor(values, dtype=torch.float32),)


def test_joint_constraints_have_expected_normalized_displacement() -> None:
    certificate = parent_acceptance_feasibility(
        task_gradients=[(torch.tensor([1.0, 0.0]),), (torch.tensor([0.0, 1.0]),)],
        base_loss_deltas=[0.001, 0.001],
        parameter_radii=[0.1],
        parameter_numels=[2],
        trust_radius=0.011,
    )

    assert certificate.linearly_feasible
    assert certificate.solver_success
    assert certificate.feasible_at_trust_radius
    assert certificate.minimum_normalized_rms == pytest.approx(0.01, rel=1e-5)
    assert certificate.active_constraint_count == 2


def test_conflicting_fold_constraints_are_infeasible() -> None:
    certificate = parent_acceptance_feasibility(
        task_gradients=[_row(1.0), _row(-1.0)],
        base_loss_deltas=[0.001, 0.001],
        parameter_radii=[0.1],
        parameter_numels=[1],
    )

    assert not certificate.linearly_feasible
    assert not certificate.feasible_at_trust_radius
    assert certificate.solver_success
    assert certificate.minimum_normalized_rms is None


def test_feasible_without_an_update_has_zero_displacement() -> None:
    certificate = parent_acceptance_feasibility(
        task_gradients=[_row(1.0), _row(-1.0)],
        base_loss_deltas=[-0.01, -0.02],
        parameter_radii=[0.1],
        parameter_numels=[1],
    )

    assert certificate.linearly_feasible
    assert certificate.solver_success
    assert certificate.minimum_normalized_rms == 0.0
    assert certificate.feasible_at_trust_radius


def test_trust_region_distinguishes_feasible_from_too_far() -> None:
    certificate = parent_acceptance_feasibility(
        task_gradients=[_row(1.0), _row(1.0)],
        base_loss_deltas=[0.02, 0.01],
        parameter_radii=[0.1],
        parameter_numels=[1],
        trust_radius=0.15,
    )

    assert certificate.linearly_feasible
    assert certificate.minimum_normalized_rms == pytest.approx(0.2, rel=1e-5)
    assert not certificate.feasible_at_trust_radius


def test_gradient_layout_must_match_declared_parameter_size() -> None:
    with pytest.raises(ValueError, match="parameter size"):
        parent_acceptance_feasibility(
            task_gradients=[_row(1.0), _row(1.0)],
            base_loss_deltas=[0.0, 0.0],
            parameter_radii=[0.1],
            parameter_numels=[2],
        )
