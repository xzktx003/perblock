import numpy as np
import pytest
import torch

from research_propagation.block_interaction_router import (
    exact_quadratic_router,
    selection_jaccard,
    stable_prefix,
    subset_surrogate,
    token_stratified_inner_product,
)


def test_stratified_inner_product_matches_constant_tokens():
    delta = torch.ones(8, 3)
    grad = torch.full_like(delta, 2.0)
    assert token_stratified_inner_product(delta, grad, strata=4).item() == pytest.approx(6.0)


def test_exact_router_accounts_for_cross_block_curvature():
    linear = np.array([-5.0, -4.9, -4.8, -1.0])
    features = np.array([[10.0, -10.0, 0.0, 0.0], [-10.0, 10.0, 0.0, 0.0]])
    result = exact_quadratic_router(linear, features, budget=2, curvature_weight=1.0)
    assert result.blocks == (0, 1)
    assert result.linear == pytest.approx(-9.9)
    assert result.quadratic == pytest.approx(0.0)


def test_surrogate_rejects_duplicate_and_nonfinite_blocks():
    with pytest.raises(ValueError):
        subset_surrogate([1.0, 2.0], [[1.0, 2.0]], [0, 0])
    with pytest.raises(ValueError):
        subset_surrogate([float("nan")], [[1.0]], [0])


def test_stability_helpers():
    assert selection_jaccard([1, 2], [2, 1]) == 1.0
    assert selection_jaccard([1], [2]) == 0.0
    prefixes = [[0, 1], [0, 1], [0, 1], [0, 2]]
    assert stable_prefix(prefixes, min_projections=2, required_rounds=2) == 2
    assert stable_prefix([[0], [1]], min_projections=2, required_rounds=2) is None

