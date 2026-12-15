import pytest
import torch

from research_propagation.block_influence_sketch import (
    aggregate_block_scores,
    block_influence_sketch,
    deterministic_rademacher,
    rank_blocks,
    select_racing_pool,
)


def test_projection_is_deterministic_and_unit_signs():
    left = deterministic_rademacher(projections=4, channels=7, hash_seed=11)
    right = deterministic_rademacher(projections=4, channels=7, hash_seed=11)
    assert torch.equal(left, right)
    assert torch.allclose(left.square().sum(), torch.tensor(28.0))


def test_sketch_recovers_signed_inner_product_on_constant_vectors():
    delta = torch.ones(32, 5)
    grad = torch.full((32, 5), 2.0)
    score = block_influence_sketch(delta, grad, projections=32, strata=4, hash_seed=3)
    assert score.signed_gain == pytest.approx(-10.0, abs=1.5)
    assert score.residual_norm == pytest.approx(1.0)
    assert score.cotangent_norm == pytest.approx(2.0)


def test_stratification_and_invalid_shapes():
    delta = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    grad = torch.ones_like(delta)
    score = block_influence_sketch(delta, grad, projections=3, strata=3)
    assert score.strata == 3
    with pytest.raises(ValueError):
        block_influence_sketch(delta, grad[:, :-1])


def test_rank_and_racing_pool_are_stable():
    rows = [
        block_influence_sketch(torch.ones(8, 3) * (i + 1), torch.ones(8, 3), projections=2)
        for i in range(5)
    ]
    assert rank_blocks(rows, k=2) == [0, 1]
    pool = select_racing_pool(rows, shortlist=2, uncertainty_slots=2)
    assert len(pool) == 4
    assert pool == sorted(set(pool))


def test_aggregate_adds_fold_uncertainty():
    base = block_influence_sketch(torch.ones(8, 3), torch.ones(8, 3), projections=2)
    other = block_influence_sketch(torch.ones(8, 3) * 2, torch.ones(8, 3), projections=2)
    result = aggregate_block_scores([[base, other], [other, base]])
    assert len(result) == 2
    assert all(item.observations > 0 for item in result)
    assert all(item.confidence_radius >= 0 for item in result)
