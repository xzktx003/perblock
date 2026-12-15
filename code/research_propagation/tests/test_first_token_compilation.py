import pytest
import torch
from research_propagation.analyze_first_token_compilation import feasibility


def test_constant_spike_and_dead_channel():
    result = feasibility([[4., 0.], [4., 0.]], [[4., 0.], [4., 0.]], 4)
    assert result['fit_error'].tolist() == pytest.approx([0., 1.])
    assert result['other_token_leakage'].tolist() == pytest.approx([0., 0.])


def test_dense_constant_leaks_and_sign_variation_cannot_fit():
    result = feasibility([[2., 2.], [2., -2.]], [[4., 4.], [4., 4.]], 4)
    assert result['fit_error'].tolist() == pytest.approx([0., 1.])
    assert result['other_token_leakage'][0] == pytest.approx(1.)
    assert result['total_other_token_leakage'][0] == pytest.approx(3.)
    assert result['loo_fit_error'][1] == pytest.approx(4.)


def test_invalid_moments_rejected():
    with pytest.raises(ValueError, match='inconsistent'):
        feasibility([[4.], [4.]], [[1.], [1.]], 4)
    with pytest.raises(ValueError, match='finite'):
        feasibility([[float('nan')], [4.]], [[4.], [4.]], 4)
