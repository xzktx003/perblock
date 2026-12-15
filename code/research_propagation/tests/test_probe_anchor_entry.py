import pytest
import torch

from research_propagation.probe_anchor_entry import displacement_accounting


def test_improving_reinitialized_candidate_can_still_harm_anchor():
    row = displacement_accounting(torch.tensor([0.]), torch.tensor([10.]),
                                   torch.tensor([9.]), torch.tensor([1.]))
    assert row['training_predicted_nll_change'] == -1
    assert row['entry_predicted_nll_change'] == 10
    assert row['total_predicted_nll_change'] == 9
    assert row['total_predicted_nll_change'] == (
        row['entry_predicted_nll_change'] + row['training_predicted_nll_change'])


def test_zero_update_at_anchor_has_zero_entry_and_total():
    anchor = torch.tensor([1., -2.])
    row = displacement_accounting(anchor, anchor, anchor, torch.tensor([4., 6.]))
    assert row['entry_predicted_nll_change'] == row['total_predicted_nll_change'] == 0


def test_nonfinite_or_broadcast_displacements_rejected():
    with pytest.raises(ValueError):
        displacement_accounting(torch.ones(2), torch.ones(1), torch.ones(2), torch.ones(2))
    with pytest.raises(ValueError):
        displacement_accounting(torch.ones(1), torch.tensor([float('nan')]), torch.ones(1), torch.ones(1))
