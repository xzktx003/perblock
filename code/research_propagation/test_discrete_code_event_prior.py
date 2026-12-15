from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.discrete_code_event_prior import (  # noqa: E402
    code_boundary_margin,
    dequantized_weight_delta,
    expand_group_values,
    nearest_w3_codes,
    predicted_code_delta,
    predicted_linear_response,
    robust_fold_score,
)


def test_w3_code_margin_and_delta_respect_boundaries_and_clip() -> None:
    values = [-0.2, 0.1, 1.49, 1.51, 6.6, 7.2]

    assert nearest_w3_codes(values).tolist() == [0, 0, 1, 2, 7, 7]
    margin = code_boundary_margin(values)
    assert torch.allclose(margin, torch.tensor([0.5, 0.4, 0.01, 0.01, 0.1, 0.5]), atol=1e-6)

    updates = [-1.0, -0.41, 0.009, -0.02, 0.2, 1.0]
    # Outward moves at code 0/code 7 are illegal; sub-boundary movement is zero.
    assert predicted_code_delta(values, updates).tolist() == [0, 0, 0, -1, 0, 0]


def test_predicted_code_delta_accepts_numpy_and_safety_margin() -> None:
    values = np.array([[3.49, 3.49], [3.49, 3.49]], dtype=np.float32)
    updates = torch.tensor([[0.02, 0.02], [-0.02, -0.009]])

    no_margin = predicted_code_delta(values, updates)
    conservative = predicted_code_delta(values, updates, safety_margin=0.02)

    assert no_margin.tolist() == [[1, 1], [-1, 0]]
    assert conservative.tolist() == [[0, 0], [0, 0]]


def test_expand_group_values_supports_both_common_orientations() -> None:
    out_by_group = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    group_by_out = out_by_group.t().contiguous()

    expected = torch.tensor(
        [[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 4.0, 4.0], [5.0, 5.0, 6.0, 6.0]]
    )
    assert torch.equal(
        expand_group_values(out_by_group, out_features=3, in_features=4, group_size=2),
        expected,
    )
    assert torch.equal(
        expand_group_values(group_by_out, out_features=3, in_features=4, group_size=2),
        expected,
    )


def test_dequantized_weight_delta_and_response_are_exact_for_zero_and_events() -> None:
    code_delta = [[1, 0, -1, 0], [0, 1, 0, -1]]
    scales = [[0.5, 2.0], [1.0, 3.0]]
    weight_delta = dequantized_weight_delta(code_delta, scales, group_size=2)

    assert torch.allclose(
        weight_delta,
        torch.tensor([[0.5, 0.0, -2.0, 0.0], [0.0, 1.0, 0.0, -3.0]]),
    )
    inputs = [[1.0, 2.0, 3.0, 4.0]]
    assert torch.allclose(predicted_linear_response(inputs, weight_delta), torch.tensor([[-5.5, -10.0]]))

    zero_delta = dequantized_weight_delta(torch.zeros(2, 4), scales, group_size=2)
    assert torch.equal(zero_delta, torch.zeros(2, 4))
    assert torch.equal(predicted_linear_response(torch.zeros(3, 4), zero_delta), torch.zeros(3, 2))


def test_dequantized_weight_delta_includes_optional_scale_term() -> None:
    code_delta = torch.zeros(1, 4)
    current_codes = torch.tensor([[2, 3, 4, 5]])
    zeros = torch.tensor([[1.0, 2.0]])
    scale_delta = torch.tensor([[0.1, -0.2]])

    weight_delta = dequantized_weight_delta(
        code_delta,
        scales=torch.ones(1, 2),
        current_codes=current_codes,
        zeros=zeros,
        scale_delta=scale_delta,
        group_size=2,
    )

    assert torch.allclose(weight_delta, torch.tensor([[0.1, 0.2, -0.4, -0.6]]))


def test_robust_fold_score_penalizes_instability_without_clipping_negative_gains() -> None:
    result = robust_fold_score(
        [1.0, -2.0, 4.0],
        standard_error_weight=0.5,
        min_events=5,
        event_count=3,
        event_penalty_weight=0.25,
        module_concentration=0.5,
        concentration_weight=0.2,
        sign_agreement=0.75,
        sign_weight=0.4,
        response_norm=2.0,
        response_weight=0.05,
    )

    assert result.folds == 3
    assert result.mean_gain == pytest.approx(1.0)
    assert result.standard_error > 0
    assert result.event_penalty == pytest.approx(0.5)
    assert result.concentration_penalty == pytest.approx(0.1)
    assert result.sign_penalty == pytest.approx(0.1)
    assert result.response_penalty == pytest.approx(0.1)
    assert result.score < result.mean_gain

    negative = robust_fold_score([-1.0, -3.0], standard_error_weight=0.0)
    assert negative.mean_gain == pytest.approx(-2.0)
    assert negative.score == pytest.approx(-2.0)


def test_invalid_shapes_and_nonfinite_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="match values shape"):
        predicted_code_delta([1.0, 2.0], [[0.1, 0.2]])
    with pytest.raises(ValueError, match="only -1, 0, and \\+1"):
        dequantized_weight_delta([[2]], [[1.0]], group_size=1)
    with pytest.raises(ValueError, match="finite"):
        robust_fold_score([1.0, float("nan")])
