from copy import deepcopy
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from research_propagation.pre_generation_diagnostic import (
    correction_statistics, diagnose_segment, mean_repair_upper_bounds, rank_k_capture_ratio,
)


def test_taylor_signal_has_improvement_sign():
    x = torch.tensor([2., -1.], requires_grad=True)
    x.square().sum().backward()
    correction = -.01*x.detach()
    stats = correction_statistics(correction, x.grad)
    assert stats['predicted_nll_improvement'] > 0
    assert abs(stats['predicted_nll_improvement'] - float(x.square().sum()-(x+correction).square().sum())) < .001
    assert abs(stats['predicted_nll_improvement']) <= stats['repair_upper_bound'] + 1e-7


def test_repair_upper_bound_is_direction_agnostic_and_tight_for_collinear_vectors():
    gradient = torch.tensor([3., 4.])
    aligned = torch.tensor([-6., -8.])
    opposed = -aligned
    positive = correction_statistics(aligned, gradient)
    negative = correction_statistics(opposed, gradient)
    assert positive['repair_upper_bound'] == negative['repair_upper_bound'] == 50.
    assert positive['predicted_nll_improvement'] == 50.
    assert negative['predicted_nll_improvement'] == -50.


def test_legacy_records_can_derive_mean_repair_upper_bound():
    records = [
        {'blocks': [{'block': 0, 'correction_squared_norm': 4., 'gradient_squared_norm': 9.}]},
        {'blocks': [{'block': 0, 'correction_squared_norm': 16., 'gradient_squared_norm': 1.}]},
    ]
    assert mean_repair_upper_bounds(records) == [5.]


def test_rank_k_capture_ratio_is_bounded_and_detects_low_rank_correction():
    left = torch.tensor([[1., 2.], [3., 6.], [-2., -4.]])
    assert rank_k_capture_ratio(left, rank=1, oversample=0) > .99999
    assert rank_k_capture_ratio(torch.zeros(3, 2), rank=1, oversample=0) == 0.
    assert 0. <= rank_k_capture_ratio(torch.eye(8), rank=2, oversample=1) <= 1.


def test_diagnostic_does_not_update_weights_and_zero_correction_is_zero():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, attention_dropout=0.)).eval()
    reference = deepcopy(model)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    _, rows = diagnose_segment(model, reference, torch.tensor([[1,2,3,4]]))
    assert len(rows)==2
    assert all(r['predicted_nll_improvement']==0 and r['local_error_mse']==0
               and r['repair_upper_bound']==0 and r['rank16_capture_ratio']==0 for r in rows)
    assert all(p.grad is None for p in model.parameters())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)
    assert not any(layer._forward_hooks for layer in model.model.layers)
