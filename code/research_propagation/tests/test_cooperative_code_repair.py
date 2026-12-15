import pytest
import torch

from research_propagation.cooperative_code_repair import select_cooperative_actions
from research_propagation.cooperative_code_repair import select_budget_matched_actions


def test_shared_budget_matches_count_and_cap_but_allows_harmful_action():
    args = ([4., 3., 2.], [-1., 2., 2.], [1., 1., 1.], [0, 1, 2])
    assert select_budget_matched_actions(*args, count=2, energy_cap=2., require_shared_budget=True) == [0, 1]
    assert select_budget_matched_actions(*args, count=1, energy_cap=1., require_shared_budget=True) == [1]
    assert select_budget_matched_actions(*args, count=1, energy_cap=1., require_shared_budget=False) == [0]
    assert select_budget_matched_actions(*args, count=2, energy_cap=1., require_shared_budget=True) is None


def test_pair_can_improve_when_no_single_is_feasible():
    # Correlated input channels: two opposite integer steps compensate.
    residual = torch.tensor([-1., -1.])
    responses = torch.tensor([[2., 2.], [-1.5, -1.5]])
    gains = torch.tensor([2., -1.5])
    single = select_cooperative_actions(residual, responses, gains, [0, 1], max_edits=1)
    pair = select_cooperative_actions(residual, responses, gains, [0, 1])
    assert single['indices'] == []
    assert pair['indices'] == [0, 1]
    actual = ((residual + responses.sum(0)).square() - residual.square()).mean()
    assert pair['local_reconstruction_change'] == pytest.approx(float(actual))
    assert pair['interaction_term'] == pytest.approx(-6.)
    assert pair['task_predicted_gain'] == pytest.approx(.5)
    ablated = select_cooperative_actions(residual, responses, gains, [0, 1], include_interactions=False)
    assert ablated['indices'] == []


def test_conflicting_directions_cannot_be_combined():
    result = select_cooperative_actions([-1.], [[2.], [-1.5]], [2., -1.5], [0, 0])
    assert result['indices'] == []


def test_positive_task_gain_required_and_ties_are_deterministic():
    result = select_cooperative_actions([-1.], [[.5], [.5]], [1., 1.], [0, 0])
    assert result['indices'] == [0]
    assert select_cooperative_actions([-1.], [[.5]], [-1.], [0])['indices'] == []


@pytest.mark.parametrize('residual,responses,gains,coordinates', [
    ([], [[]], [1.], [0]), ([1.], [[float('nan')]], [1.], [0]),
    ([1.], [[1., 2.]], [1.], [0]), ([1.], [[1.]], [], [0]),
])
def test_invalid_banks_are_rejected(residual, responses, gains, coordinates):
    with pytest.raises(ValueError):
        select_cooperative_actions(residual, responses, gains, coordinates)
