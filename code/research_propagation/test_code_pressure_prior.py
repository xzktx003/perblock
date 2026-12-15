from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.code_pressure_prior import legal_signed_code_pressure  # noqa: E402


def test_residual_directed_moves_respect_w3_boundaries_and_stable_ties() -> None:
    codes = torch.tensor([[0, 3, 7, 4]])
    fp_weight = torch.tensor([[-1.0, 4.0, 8.0, 1.0]])

    summary = legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 4),
        fp_weight=fp_weight,
        weight_gradient=torch.zeros(1, 4),
        input_energy=torch.ones(4),
        group_size=1,
        budget=4,
    )

    assert summary.legal_actions == 6
    assert summary.positive_actions == 2
    assert [(a.column, a.direction) for a in summary.selected_actions] == [(3, -1), (1, 1)]
    assert summary.selected_residual_gain == pytest.approx(6.0)
    assert summary.selected_task_gain == pytest.approx(0.0)
    assert summary.lower_pressure_bound == pytest.approx(summary.upper_pressure_bound)


def test_task_cotangent_adds_to_residual_pressure_without_changing_legality() -> None:
    codes = torch.tensor([[4, 4]])
    # Both coordinates are helped by decreasing the integer code, but the first
    # coordinate also has a task cotangent that strongly favours the same move.
    fp_weight = torch.tensor([[1.0, 1.0]])
    gradient = torch.tensor([[3.0, 0.0]])

    summary = legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 2),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=torch.ones(2),
        group_size=1,
        budget=1,
    )

    assert [(a.column, a.direction) for a in summary.selected_actions] == [(0, -1)]
    assert summary.selected_task_gain == pytest.approx(3.0)
    assert summary.selected_residual_gain == pytest.approx(5.0)
    assert summary.selected_joint_gain == pytest.approx(8.0)


def test_activation_energy_normalization_prefers_cheap_response_when_pressure_is_task_dominated() -> None:
    codes = torch.tensor([[4, 4]])
    fp_weight = torch.tensor([[2.5, 2.5]])
    gradient = torch.tensor([[1.0, 1.0]])

    summary = legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 2),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=torch.tensor([1e-4, 1.0]),
        group_size=1,
        budget=1,
    )

    action = summary.selected_actions[0]
    assert (action.column, action.direction) == (0, -1)
    assert action.joint_gain == pytest.approx(1.0002)
    assert action.normalized_pressure > 100 * summary.selected_actions[0].joint_gain / 2


def test_fold_robust_aggregation_reports_lower_and_upper_pressure_bounds() -> None:
    codes = torch.tensor([[4]])
    fp_weight = torch.tensor([[6.0]])
    gradient = torch.tensor([[[-4.0]], [[0.0]]])

    summary = legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 1),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=torch.ones(2, 1),
        group_size=1,
        budget=1,
    )

    assert summary.folds == 2
    assert [(a.column, a.direction) for a in summary.selected_actions] == [(0, 1)]
    assert summary.mean_fold_gain == pytest.approx(5.0)
    assert summary.standard_error == pytest.approx(2.0)
    assert summary.lower_pressure_bound == pytest.approx(3.0)
    assert summary.upper_pressure_bound == pytest.approx(7.0)
    assert summary.stable_score == pytest.approx(3.0)


def test_invalid_shapes_ranges_and_fold_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="inside \\[0, 7\\]"):
        legal_signed_code_pressure([[8]], [[1.0]], [[0.0]], [[0.0]], [1.0], group_size=1)
    with pytest.raises(ValueError, match="divisible"):
        legal_signed_code_pressure([[1, 2, 3]], [[1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [1.0, 1.0, 1.0], group_size=2)
    with pytest.raises(ValueError, match="fold dimensions"):
        legal_signed_code_pressure(
            [[4]],
            [[1.0]],
            [[0.0]],
            torch.zeros(2, 1, 1),
            torch.ones(3, 1),
            group_size=1,
        )
