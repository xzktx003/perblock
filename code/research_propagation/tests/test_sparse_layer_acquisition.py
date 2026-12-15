import pytest
from research_propagation.probe_sparse_layer_acquisition import rank_layers


def test_minimum_is_not_mean_and_ties_use_layer_index():
    rows = {0:[9.,9.,-1.], 1:[2.,2.,2.], 2:[2.,2.,2.]}
    assert rank_layers(rows,2) == {'mean_gain':[0,1], 'minimum_gain':[1,2]}


def test_invalid_scores_rejected():
    with pytest.raises(ValueError):
        rank_layers({0:[1.,2.]},1)
    with pytest.raises(ValueError):
        rank_layers({0:[1.,2.,float('nan')]},1)


def test_interaction_residual_includes_extra_frozen_rules():
    from research_propagation.evaluate_sparse_layer_acquisition import interaction_residuals
    results={
        'single_0':{'layers':[0], 'audit':{'mean_nll':1.8}},
        'single_1':{'layers':[1], 'audit':{'mean_nll':1.7}},
        'terminal_gram':{'layers':[0,1], 'audit':{'mean_nll':1.9}},
    }
    result=interaction_residuals(results,2.0)
    assert set(result)=={'terminal_gram'}
    assert result['terminal_gram']['sum_single_nll_changes']==pytest.approx(-.5)
    assert result['terminal_gram']['joint_nll_change']==pytest.approx(-.1)
    assert result['terminal_gram']['nonadditive_residual']==pytest.approx(.4)
    del results['single_1']
    with pytest.raises(KeyError):
        interaction_residuals(results,2.0)
