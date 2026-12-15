import pytest
import torch
import torch.nn.functional as F

from research_propagation.option_action_response import (
    anchor_margin_responses, continuation_score, sparse_linear_response,
)


def test_continuation_excludes_context_and_last_logit():
    logits = torch.tensor([[1., 2., 3.], [3., 1., 2.], [2., 3., 1.],
                           [4., 1., 2.]], requires_grad=True)
    ids = torch.tensor([0, 1, 2, 0])
    result = continuation_score(logits, ids, 2, choice_characters=7)
    expected = (F.log_softmax(logits[1], -1)[2] + F.log_softmax(logits[2], -1)[0])/7
    torch.testing.assert_close(result, expected)
    result.backward()
    assert not logits.grad[0].any() and not logits.grad[-1].any()
    assert logits.grad[1:3].abs().sum() > 0


def test_character_normalization_can_change_winner():
    logits = torch.zeros(3, 2)
    ids = torch.tensor([0, 1, 1])
    raw = continuation_score(logits, ids, 1)
    normalized = continuation_score(logits, ids, 1, choice_characters=10)
    torch.testing.assert_close(normalized, raw/10)
    assert normalized != raw/2  # Not token averaging.


def test_all_competitors_detect_non_runner_up_crossing():
    scores = torch.tensor([3., 2., 1.])
    responses = torch.tensor([[0.], [0.], [3.]])
    winner, others, margins, derivatives = anchor_margin_responses(scores, responses)
    assert winner == 0 and others == [1, 2]
    torch.testing.assert_close(margins + derivatives[:, 0], torch.tensor([1., -1.]))


@pytest.mark.parametrize('scores', [torch.tensor([1., 1.]), torch.tensor([float('nan'), 0.])])
def test_ties_and_nonfinite_scores_rejected(scores):
    with pytest.raises(ValueError):
        anchor_margin_responses(scores, torch.zeros(2, 1))


def test_sparse_contraction_matches_autograd_direction():
    x = torch.tensor([[1., 2., -1.], [2., 0., 3.]])
    weight = torch.tensor([[.2, -.1, .3], [.1, .4, -.2]], requires_grad=True)
    delta = torch.tensor([[0., .125, 0.], [-.25, 0., 0.]])
    output = x @ weight.t()
    score = output.sin().sum()
    grad_output, grad_weight = torch.autograd.grad(score, (output, weight))
    predicted = sparse_linear_response(x, grad_output, delta.to_sparse())
    torch.testing.assert_close(predicted, (grad_weight*delta).double().sum(), atol=1e-7, rtol=1e-6)
    # Nonlinear finite edits are intentionally not equated to the derivative.
    actual = ((x @ (weight.detach()+delta).t()).sin().sum()-score.detach()).double()
    assert abs(predicted-actual) > 1e-3


def test_invalid_lengths_and_displacement_rejected():
    with pytest.raises(ValueError):
        continuation_score(torch.zeros(3, 2), torch.tensor([0, 1, 0]), 3)
    with pytest.raises(ValueError):
        continuation_score(torch.zeros(3, 2), torch.tensor([0, 1, 0]), 1, choice_characters=0)
    with pytest.raises(ValueError):
        sparse_linear_response(torch.zeros(2, 3), torch.zeros(2, 2), torch.zeros(2, 3))
