from __future__ import annotations

import pytest
import torch

from research_propagation.evaluate_teacher_alignment import alignment_batch_statistics


def test_alignment_statistics_detect_flip_and_margin_violation() -> None:
    teacher_values = torch.tensor([[[3.0, 1.0], [2.0, 1.5]]])
    teacher_indices = torch.tensor([[[0, 1], [1, 0]]])
    student_logits = torch.tensor([[[0.0, 2.0, -1.0], [0.0, 2.0, -1.0]]])

    stats = alignment_batch_statistics(
        teacher_values,
        teacher_indices,
        student_logits,
        temperature=1.0,
        margin_cap=4.0,
        fragile_threshold=1.0,
    )

    assert stats["tokens"] == 2
    assert stats["agreements"] == 1
    assert stats["fragile_tokens"] == 1
    assert stats["fragile_agreements"] == 1
    assert stats["confident_tokens"] == 1
    assert stats["confident_flips"] == 1
    assert float(stats["margin_violation_sum"]) > 0.0


def test_alignment_statistics_reject_invalid_shapes() -> None:
    values = torch.ones(1, 2, 2)
    indices = torch.zeros(1, 2, 2, dtype=torch.long)
    with pytest.raises(ValueError, match="token shapes"):
        alignment_batch_statistics(
            values,
            indices,
            torch.ones(1, 3, 4),
            temperature=1.0,
            margin_cap=4.0,
            fragile_threshold=1.0,
        )


def test_teacher_cap_alone_does_not_bound_legacy_violation() -> None:
    stats = alignment_batch_statistics(
        torch.tensor([[[4., 0.]]]), torch.tensor([[[0, 1]]]),
        torch.tensor([[[-100., 0.]]]), temperature=1., margin_cap=4., fragile_threshold=1.,
    )
    assert stats['margin_violation_sum'] == 104.


def test_explicit_bounded_violation_clips_final_loss_and_preserves_flips() -> None:
    args = (torch.tensor([[[4., 0.]]]), torch.tensor([[[0, 1]]]), torch.tensor([[[-100., 0.]]]))
    kwargs = dict(temperature=1., margin_cap=4., fragile_threshold=1.)
    legacy = alignment_batch_statistics(*args, **kwargs)
    bounded = alignment_batch_statistics(*args, **kwargs, clip_margin_violation=True)
    assert bounded['margin_violation_sum'] == 4.
    assert bounded['confident_flips'] == legacy['confident_flips'] == 1
    assert bounded['tokens'] == legacy['tokens']
