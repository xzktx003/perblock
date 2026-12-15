from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.code_pressure_prior import legal_signed_code_pressure  # noqa: E402
from research_propagation.fast_code_pressure import fast_legal_signed_code_pressure  # noqa: E402


def _action_key(action) -> tuple[int, int, int]:
    return (action.row, action.column, action.direction)


def test_fast_full_prefilter_matches_reference_small_matrix() -> None:
    codes = torch.tensor([[0, 3, 7, 4], [2, 5, 1, 6]])
    fp_weight = torch.tensor([[-1.0, 4.0, 8.0, 1.0], [3.2, 3.0, 3.0, 4.5]])
    gradient = torch.tensor(
        [
            [[0.0, -0.5, 0.0, 0.25], [-0.1, 0.0, -0.2, 0.0]],
            [[0.0, -0.1, 0.0, 0.75], [-0.3, 0.0, -0.4, 0.0]],
        ]
    )
    input_energy = torch.tensor([[1.0, 0.8, 0.5, 1.2], [1.5, 0.7, 0.5, 0.9]])

    reference = legal_signed_code_pressure(
        codes,
        scales=torch.ones(2, 4),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=input_energy,
        group_size=1,
        budget=3,
    )
    fast = fast_legal_signed_code_pressure(
        codes,
        scales=torch.ones(2, 4),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=input_energy,
        group_size=1,
        budget=3,
        dtype=torch.float32,
    )

    assert fast.audit["is_exact_coordinate_prefilter"] is True
    assert fast.summary.legal_actions == reference.legal_actions
    assert fast.summary.positive_actions == reference.positive_actions
    assert [_action_key(a) for a in fast.summary.selected_actions] == [
        _action_key(a) for a in reference.selected_actions
    ]
    assert fast.summary.selected_joint_gain == pytest.approx(reference.selected_joint_gain, rel=2e-6)
    assert fast.summary.selected_task_gain == pytest.approx(reference.selected_task_gain, rel=2e-6)
    assert fast.summary.selected_residual_gain == pytest.approx(reference.selected_residual_gain, rel=2e-6)
    assert fast.summary.stable_score == pytest.approx(reference.stable_score, rel=2e-6)


def test_w3_boundaries_and_deterministic_tie_break_match_reference() -> None:
    codes = torch.tensor([[0, 3, 7, 4]])
    fp_weight = torch.tensor([[-1.0, 4.0, 8.0, 1.0]])

    first = fast_legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 4),
        fp_weight=fp_weight,
        weight_gradient=torch.zeros(1, 4),
        input_energy=torch.ones(4),
        group_size=1,
        budget=4,
    ).summary
    second = fast_legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 4),
        fp_weight=fp_weight,
        weight_gradient=torch.zeros(1, 4),
        input_energy=torch.ones(4),
        group_size=1,
        budget=4,
    ).summary

    assert first.legal_actions == 6
    assert first.positive_actions == 2
    assert [_action_key(a) for a in first.selected_actions] == [(0, 3, -1), (0, 1, 1)]
    assert [_action_key(a) for a in second.selected_actions] == [_action_key(a) for a in first.selected_actions]
    assert first.selected_residual_gain == pytest.approx(6.0)


def test_top_r_prefilter_reports_coverage_and_best_omitted_pressure() -> None:
    codes = torch.tensor([[4, 4, 4, 4]])
    fp_weight = torch.tensor([[1.0, 1.1, 1.2, 1.3]])
    gradient = torch.zeros_like(fp_weight)

    full = fast_legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 4),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=torch.ones(4),
        group_size=1,
        budget=4,
    )
    top2 = fast_legal_signed_code_pressure(
        codes,
        scales=torch.ones(1, 4),
        fp_weight=fp_weight,
        weight_gradient=gradient,
        input_energy=torch.ones(4),
        group_size=1,
        budget=4,
        candidate_budget=2,
    )

    assert full.summary.positive_actions == 4
    assert top2.summary.positive_actions == 4
    assert len(top2.summary.selected_actions) == 2
    assert top2.audit["approximation"] == "top_r_coordinate_prefilter"
    assert top2.audit["candidate_coverage_fraction"] == pytest.approx(0.5)
    assert 0.0 < float(top2.audit["retained_score_mass_fraction"]) < 1.0
    assert float(top2.audit["best_omitted_normalized_pressure"]) > 0.0
    assert [_action_key(a) for a in top2.summary.selected_actions] == [
        _action_key(a) for a in full.summary.selected_actions[:2]
    ]


def test_validation_rejects_invalid_candidate_budget_and_fold_mismatch() -> None:
    with pytest.raises(ValueError, match="candidate_budget"):
        fast_legal_signed_code_pressure(
            [[4]],
            [[1.0]],
            [[0.0]],
            [[0.0]],
            [1.0],
            group_size=1,
            candidate_budget=2,
        )
    with pytest.raises(ValueError, match="fold dimensions"):
        fast_legal_signed_code_pressure(
            [[4]],
            [[1.0]],
            [[0.0]],
            torch.zeros(2, 1, 1),
            torch.ones(3, 1),
            group_size=1,
        )
