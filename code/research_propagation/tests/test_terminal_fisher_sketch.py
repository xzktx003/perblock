import itertools
import torch
import pytest
from research_propagation.terminal_fisher_sketch import fisher_cotangent, sketch_gram, cross_residual, exact_quadratic_selection


def test_exact_layer_budget_keeps_beneficial_negative_cross_terms():
    result = exact_quadratic_selection([-1.,-1.,-.9],[[1.,1.,-1.],[1.,1.,-1.],[-1.,-1.,1.]],2)
    assert result['layers']==[0,2]
    assert result['diagonal_only_layers']==[0,1]
    assert result['surrogate_change']==pytest.approx(-1.9)
    assert result['combinations_evaluated']==3


def test_exact_rademacher_covariance_and_mean_token_normalization():
    p = torch.tensor([[.2,.8],[.7,.3]],dtype=torch.float64)
    draws = [fisher_cotangent(p,torch.tensor(v,dtype=torch.float64).reshape(2,2)).flatten()
             for v in itertools.product((-1.,1.),repeat=4)]
    covariance = sketch_gram(torch.stack(draws))
    expected = torch.block_diag(*[(torch.diag(q)-q[:,None]*q[None,:])/2 for q in p])
    assert torch.allclose(covariance,expected,atol=1e-12)


def test_negative_interaction_is_preserved():
    k = sketch_gram([[1.,-2.],[-1.,2.]])
    assert cross_residual(k,[0,1]) == -2.
    assert torch.linalg.eigvalsh(k).min() >= -1e-12


def test_projection_is_detached():
    p = torch.tensor([[.5,.5]],requires_grad=True)
    assert not fisher_cotangent(p,torch.ones_like(p)).requires_grad
    with pytest.raises(ValueError):
        fisher_cotangent(p*2,torch.ones_like(p))


def test_paired_quadratic_contrast_preserves_shared_noise_cancellation():
    from research_propagation.terminal_fisher_sketch import paired_quadratic_estimate
    features=[[1.,2.],[2.,1.],[3.,4.]]
    identical=paired_quadratic_estimate(features,[0,1],[1,0])
    assert identical['left_minus_right_quadratic']==0
    assert identical['projection_standard_error']==0
    result=paired_quadratic_estimate(features,[0],[1])
    import numpy as np
    differences=np.array([-1.5,1.5,-3.5])
    assert result['left_minus_right_quadratic']==pytest.approx(differences.mean())
    assert result['projection_standard_error']==pytest.approx(differences.std(ddof=1)/np.sqrt(3))
    for bad in ([], [0,0], [-1], [2], [0.5]):
        with pytest.raises(ValueError):
            paired_quadratic_estimate(features,bad,[1])


def test_conditional_step_uses_current_scores_and_excludes_prior_actions():
    from research_propagation.terminal_fisher_sketch import next_conditional_layer
    k=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]
    assert next_conditional_layer([-3.,-2.,-1.],k,[])==0
    assert next_conditional_layer([-3.,-.2,-1.],k,[0])==2
    assert next_conditional_layer([-3.,-1.,-1.],k,[0])==1
    with pytest.raises(ValueError):
        next_conditional_layer([-3.,-2.,-1.],k,[0,1,2])
