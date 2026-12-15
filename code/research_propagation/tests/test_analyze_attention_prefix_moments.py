import pytest
import torch
from research_propagation.analyze_attention_prefix_moments import fit_and_audit


def test_fit_freezes_training_choice_and_coefficient():
    mm = torch.tensor([[[[4., 4.]]]] * 4, dtype=torch.float64)
    md = torch.tensor([[[[2., 0.]]], [[[2., 0.]]], [[[0., 2.]]], [[[0., 2.]]]], dtype=torch.float64)
    dd = torch.ones(4, 1, 1, dtype=torch.float64)
    result = fit_and_audit(mm, md, dd)
    assert result['chosen'].item() == 0
    assert result['coefficient'][0,0,0] == .5
    assert result['train_error'][0,0,0] == 0
    assert result['audit_error'][0,0,0] == 2


def test_no_prefix_energy_is_not_perfect_fit():
    with pytest.raises(ValueError, match='nonzero'):
        fit_and_audit(torch.ones(4, 1, 1, 2), torch.zeros(4, 1, 1, 2), torch.zeros(4, 1, 1))
