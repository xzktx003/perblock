from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from propagation_loss import (  # noqa: E402
    allocate_iteration_budget,
    normalize_curvature_factor,
    normalize_channel_price,
    propagation_adjoint_loss,
    propagation_cvar_loss,
    propagation_curvature_loss,
)


def test_normalize_channel_price_is_finite_positive_and_mean_one():
    price = normalize_channel_price(torch.tensor([0.0, 1.0, 1000.0]))
    assert torch.isfinite(price).all()
    assert torch.all(price > 0)
    assert price.mean().item() == pytest.approx(1.0)


def test_uniform_price_mean_matches_mse():
    reference = torch.zeros(2, 3, 4)
    quantized = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10
    result = propagation_cvar_loss(
        reference,
        quantized,
        torch.ones(4),
        cvar_weight=0.0,
    )
    assert result.loss.item() == pytest.approx(torch.nn.functional.mse_loss(quantized, reference).item())


def test_channel_price_changes_gradient_direction_not_only_scale():
    reference = torch.zeros(1, 1, 2)
    quantized = torch.tensor([[[1.0, 1.0]]], requires_grad=True)
    result = propagation_cvar_loss(
        reference,
        quantized,
        torch.tensor([10.0, 1.0]),
        cvar_weight=0.0,
    )
    result.loss.backward()
    ratio = quantized.grad[0, 0, 0] / quantized.grad[0, 0, 1]
    assert ratio.item() == pytest.approx(10.0)


def test_cvar_focuses_tail_tokens_and_respects_mask():
    reference = torch.zeros(1, 4, 1)
    quantized = torch.tensor([[[1.0], [2.0], [10.0], [100.0]]], requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0]])
    result = propagation_cvar_loss(
        reference,
        quantized,
        torch.ones(1),
        attention_mask=mask,
        cvar_alpha=0.67,
        cvar_weight=1.0,
    )
    assert result.valid_tokens == 3
    assert result.cvar.item() == pytest.approx(100.0)
    result.loss.backward()
    assert quantized.grad[0, 2, 0].abs() > 0
    assert quantized.grad[0, 3, 0] == 0


def test_iteration_budget_preserves_total_and_prefers_high_mass():
    budget = allocate_iteration_budget(
        {"low": 1.0, "middle": 4.0, "high": 16.0},
        base_iters=100,
        strength=0.5,
        min_ratio=0.5,
        max_ratio=1.5,
    )
    assert sum(budget.values()) == 300
    assert budget["low"] <= budget["middle"] <= budget["high"]
    assert all(50 <= value <= 150 for value in budget.values())


def test_price_power_shrinkage_interpolates_to_uniform():
    raw = torch.tensor([0.1, 1.0, 10.0])
    uniform = normalize_channel_price(raw.pow(0.0))
    shrunk = normalize_channel_price(raw.pow(0.25))
    full = normalize_channel_price(raw)
    assert torch.allclose(uniform, torch.ones_like(uniform))
    assert shrunk.std() < full.std()


def test_curvature_factor_has_mean_one_diagonal():
    factor = normalize_curvature_factor(torch.tensor([[2.0, 0.0], [0.0, 1.0]]))
    diagonal = factor.square().sum(dim=0)
    assert diagonal.mean().item() == pytest.approx(1.0)


def test_lowrank_curvature_detects_cross_channel_cancellation():
    reference = torch.zeros(1, 1, 2)
    aligned = torch.tensor([[[1.0, 1.0]]])
    cancelled = torch.tensor([[[1.0, -1.0]]])
    factor = torch.tensor([[1.0, 1.0]])
    aligned_loss = propagation_curvature_loss(
        reference,
        aligned,
        torch.ones(2),
        factor,
        curvature_mix=1.0,
    ).loss
    cancelled_loss = propagation_curvature_loss(
        reference,
        cancelled,
        torch.ones(2),
        factor,
        curvature_mix=1.0,
    ).loss
    assert aligned_loss > 0
    assert cancelled_loss.item() == pytest.approx(0.0)


def test_zero_curvature_mix_recovers_price_weighted_mean():
    reference = torch.zeros(2, 3, 2)
    quantized = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2) / 10
    price = torch.tensor([3.0, 1.0])
    factor = torch.tensor([[1.0, -1.0]])
    expected = propagation_cvar_loss(
        reference, quantized, price, cvar_weight=0.0
    ).loss
    actual = propagation_curvature_loss(
        reference,
        quantized,
        price,
        factor,
        curvature_mix=0.0,
    ).loss
    assert actual.item() == pytest.approx(expected.item())


def test_trajectory_adjoint_retains_cross_token_cancellation():
    reference = torch.zeros(1, 2, 1)
    factor = torch.ones(1, 2, 1)
    positions = torch.tensor([[0, 1]])
    aligned = torch.tensor([[[1.0], [1.0]]])
    cancelled = torch.tensor([[[1.0], [-1.0]]])
    aligned_loss = propagation_adjoint_loss(
        reference,
        aligned,
        positions,
        factor,
        adjoint_mix=1.0,
    ).loss
    cancelled_loss = propagation_adjoint_loss(
        reference,
        cancelled,
        positions,
        factor,
        adjoint_mix=1.0,
    ).loss
    assert aligned_loss.item() == pytest.approx(2.0)
    assert cancelled_loss.item() == pytest.approx(0.0)


def test_zero_adjoint_mix_recovers_mse():
    reference = torch.zeros(1, 3, 2)
    quantized = torch.arange(6, dtype=torch.float32).reshape(1, 3, 2) / 10
    result = propagation_adjoint_loss(
        reference,
        quantized,
        torch.tensor([[0, 2]]),
        torch.ones(1, 2, 2),
        adjoint_mix=0.0,
    )
    assert result.loss.item() == pytest.approx(
        torch.nn.functional.mse_loss(quantized, reference).item()
    )
