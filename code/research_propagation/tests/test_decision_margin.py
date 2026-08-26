from __future__ import annotations

import pytest
import torch

from research_propagation.decision_margin import teacher_margin_hinge
from research_propagation.quantize_consumer_projected import _distribution_loss


def test_matching_teacher_distribution_has_zero_margin_violation() -> None:
    probs = torch.tensor([[0.70, 0.20, 0.10]], dtype=torch.float32)

    loss = teacher_margin_hinge(probs, probs)

    assert float(loss) == pytest.approx(0.0, abs=1e-7)


def test_teacher_top1_flip_has_positive_loss_and_finite_gradient() -> None:
    teacher = torch.tensor([[0.60, 0.30, 0.10]], dtype=torch.float32)
    student_logits = torch.tensor([[0.0, 1.0, -1.0]], requires_grad=True)
    student = torch.softmax(student_logits, dim=-1)

    loss = teacher_margin_hinge(teacher, student)
    loss.backward()

    assert float(loss) > 0.0
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert float(student_logits.grad[0, 0]) < 0.0


def test_shape_and_hyperparameter_validation() -> None:
    probs = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        teacher_margin_hinge(probs, probs.repeat(2, 1))
    with pytest.raises(ValueError, match="margin_cap"):
        teacher_margin_hinge(probs, probs, margin_cap=0.0)


class _DummyCompressor:
    def __init__(self) -> None:
        self._output_distribution_lm_head_weight = torch.eye(3)
        self._output_distribution_lm_head_bias = None
        self._apply_output_distribution_norm = lambda value: value

    def _ensure_output_distribution_tensors(self, _device: str) -> None:
        return None

    def _select_output_distribution_hidden_states(
        self, hidden: torch.Tensor, _indices: torch.Tensor, _device: str
    ) -> torch.Tensor:
        return hidden.reshape(-1, hidden.shape[-1])


def test_terminal_distribution_loss_integrates_margin_term() -> None:
    compressor = _DummyCompressor()
    teacher_hidden = torch.tensor([[[2.0, 0.0, -1.0]]])
    student_hidden = torch.tensor([[[0.0, 2.0, -1.0]]], requires_grad=True)
    indices = torch.tensor([0])

    without_margin = _distribution_loss(
        compressor,
        student_hidden,
        teacher_hidden,
        indices,
        "cpu",
        topk=2,
        temperature=1.0,
        lambda_fwd_kl=0.1,
        lambda_margin=0.0,
        margin_cap=4.0,
    )
    with_margin = _distribution_loss(
        compressor,
        student_hidden,
        teacher_hidden,
        indices,
        "cpu",
        topk=2,
        temperature=1.0,
        lambda_fwd_kl=0.1,
        lambda_margin=0.5,
        margin_cap=4.0,
    )

    assert float(with_margin) > float(without_margin)
    with_margin.backward()
    assert student_hidden.grad is not None
    assert torch.isfinite(student_hidden.grad).all()
