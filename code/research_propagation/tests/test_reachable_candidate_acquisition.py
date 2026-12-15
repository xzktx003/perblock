import pytest
import torch

from research_propagation.reachable_candidate_acquisition import (
    aggregate_probe_rows,
    reachable_gradient_agreement,
    select_reachable_blocks,
)


def test_reachable_agreement_rewards_only_training_aligned_task_direction():
    aligned = reachable_gradient_agreement(
        [torch.tensor([3.0, 4.0])], [torch.tensor([6.0, 8.0])], [0.1]
    )
    conflict = reachable_gradient_agreement(
        [torch.tensor([3.0, 4.0])], [torch.tensor([-6.0, -8.0])], [0.1]
    )
    assert aligned.cosine == pytest.approx(1.0)
    assert aligned.aligned_descent == pytest.approx(0.5)
    assert aligned.sign_aligned_descent == pytest.approx(0.7)
    assert not aligned.conflict
    assert conflict.cosine == pytest.approx(-1.0)
    assert conflict.aligned_descent == 0.0
    assert conflict.sign_aligned_descent == 0.0
    assert conflict.conflict


def test_unreachable_parameters_cannot_inflate_score():
    result = reachable_gradient_agreement(
        [torch.tensor([1000.0]), torch.tensor([2.0])],
        [torch.tensor([1000.0]), torch.tensor([2.0])],
        [0.0, 0.5],
    )
    assert result.consumer_norm == pytest.approx(1.0)
    assert result.reconstruction_norm == pytest.approx(1.0)
    assert result.aligned_descent == pytest.approx(1.0)


def test_fp_repair_magnitude_does_not_create_quantizer_reachability():
    # An arbitrarily large unconstrained FP correction is intentionally absent
    # from the score.  Orthogonal reachable task/train gradients certify zero
    # benefit, which is the counterexample RIUB cannot express.
    result = reachable_gradient_agreement(
        [torch.tensor([1.0, 0.0])], [torch.tensor([0.0, 1.0])], [0.2]
    )
    assert result.cosine == 0.0
    assert result.aligned_descent == 0.0


def test_aggregate_and_selection_are_deterministic():
    block0 = aggregate_probe_rows([
        dict(aligned_descent=1.0, consumer_norm=1.0, reconstruction_norm=2.0,
             cosine=0.5, conflict=False),
        dict(aligned_descent=3.0, consumer_norm=3.0, reconstruction_norm=4.0,
             cosine=0.75, conflict=False),
    ])
    block1 = aggregate_probe_rows([
        dict(aligned_descent=2.5, consumer_norm=1.0, reconstruction_norm=1.0,
             cosine=-0.5, conflict=True),
        dict(aligned_descent=2.5, consumer_norm=1.0, reconstruction_norm=1.0,
             cosine=0.5, conflict=False),
    ])
    summaries = [dict(block=0, **block0), dict(block=1, **block1)]
    assert block0["acquisition_score"] == pytest.approx(3.0)
    assert block0["selected_score_mean"] == pytest.approx(2.0)
    assert select_reachable_blocks(summaries, 1) == [0]


def test_invalid_shapes_and_block_coverage_are_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        reachable_gradient_agreement(
            [torch.ones(2)], [torch.ones(3)], [0.1]
        )
    with pytest.raises(ValueError, match="cover each block"):
        select_reachable_blocks([
            dict(block=1, acquisition_score=1.0),
            dict(block=2, acquisition_score=2.0),
        ], 1)
