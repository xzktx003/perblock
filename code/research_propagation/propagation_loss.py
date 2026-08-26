"""Loss and budget primitives for propagation-aware quantizer optimization.

The functions in this module are deliberately independent from AutoRound so they
can be unit tested without loading a language model.  A channel price estimates
the diagonal of ``J^T F J`` at a Transformer block output, where ``F`` is the
teacher predictive Fisher and ``J`` maps the block output to final logits.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch


@dataclass(frozen=True)
class PropagationLossOutput:
    """Decomposed propagation loss for logging and tests."""

    loss: torch.Tensor
    mean: torch.Tensor
    cvar: torch.Tensor
    valid_tokens: int


def normalize_curvature_factor(
    factor: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    r"""Normalize a low-rank curvature factor to a mean-one diagonal.

    If ``factor`` is :math:`B \in R^{r\times d}`, the represented curvature is
    :math:`B^T B`.  Normalizing ``trace(B^T B) / d`` to one makes its quadratic
    loss directly comparable to channel-normalized MSE and prevents rank or
    estimator scale from silently changing the learning rate.
    """

    value = torch.as_tensor(factor, dtype=torch.float32)
    if value.ndim != 2 or value.shape[0] == 0 or value.shape[1] == 0:
        raise ValueError("curvature factor must have shape [rank, channels]")
    if not torch.isfinite(value).all():
        raise ValueError("curvature factor contains NaN or Inf")
    mean_diagonal = value.square().sum(dim=0).mean()
    if mean_diagonal <= eps:
        raise ValueError("curvature factor must have non-zero energy")
    return value / mean_diagonal.sqrt()


def normalize_channel_price(
    raw_price: torch.Tensor,
    *,
    min_ratio: float = 0.05,
    max_ratio: float = 20.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Return a finite, positive, mean-one diagonal propagation price."""

    price = torch.as_tensor(raw_price, dtype=torch.float32).flatten()
    if price.numel() == 0:
        raise ValueError("channel price must not be empty")
    if not torch.isfinite(price).all():
        raise ValueError("channel price contains NaN or Inf")
    if torch.any(price < 0):
        raise ValueError("channel price must be non-negative")
    if not 0 < min_ratio <= 1.0:
        raise ValueError("min_ratio must be in (0, 1]")
    if max_ratio < 1.0:
        raise ValueError("max_ratio must be at least 1")

    mean = price.mean()
    if mean <= eps:
        return torch.ones_like(price)
    price = price / mean
    price = torch.clamp(price, min=min_ratio, max=max_ratio)
    return price / price.mean().clamp_min(eps)


def _valid_token_losses(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    channel_price: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    if reference.shape != quantized.shape:
        raise ValueError(
            f"reference and quantized shapes differ: {reference.shape} vs {quantized.shape}"
        )
    if reference.ndim < 2:
        raise ValueError("hidden states must have at least token and channel dimensions")
    if channel_price.numel() != reference.shape[-1]:
        raise ValueError(
            f"price has {channel_price.numel()} channels, hidden state has {reference.shape[-1]}"
        )

    price = channel_price.to(device=quantized.device, dtype=torch.float32)
    price = normalize_channel_price(price)
    squared_error = (quantized.float() - reference.float()).square()
    token_losses = (squared_error * price).mean(dim=-1)

    if attention_mask is None:
        return token_losses.reshape(-1)
    mask = attention_mask.to(device=token_losses.device)
    while mask.ndim > token_losses.ndim and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if mask.shape != token_losses.shape:
        try:
            mask = torch.broadcast_to(mask, token_losses.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"attention mask {mask.shape} cannot broadcast to token loss {token_losses.shape}"
            ) from exc
    return token_losses[mask.bool()]


def propagation_cvar_loss(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    channel_price: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    cvar_alpha: float = 0.9,
    cvar_weight: float = 0.5,
) -> PropagationLossOutput:
    """Aggregate price-weighted token errors with a differentiable CVaR tail.

    ``cvar_alpha`` is the covered lower quantile, so 0.9 averages the largest
    10% token losses.  ``cvar_weight=0`` recovers a price-weighted mean.
    """

    if not 0 <= cvar_alpha < 1:
        raise ValueError("cvar_alpha must be in [0, 1)")
    if not 0 <= cvar_weight <= 1:
        raise ValueError("cvar_weight must be in [0, 1]")

    token_losses = _valid_token_losses(reference, quantized, channel_price, attention_mask)
    if token_losses.numel() == 0:
        zero = (quantized.float() - reference.float()).sum() * 0.0
        return PropagationLossOutput(zero, zero, zero, 0)

    mean_loss = token_losses.mean()
    tail_count = max(1, math.ceil((1.0 - cvar_alpha) * token_losses.numel()))
    cvar_loss = torch.topk(token_losses, k=tail_count, sorted=False).values.mean()
    total = (1.0 - cvar_weight) * mean_loss + cvar_weight * cvar_loss
    return PropagationLossOutput(total, mean_loss, cvar_loss, int(token_losses.numel()))


def propagation_curvature_loss(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    channel_price: torch.Tensor,
    curvature_factor: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    curvature_mix: float = 0.5,
) -> PropagationLossOutput:
    """Combine diagonal and low-rank propagation curvature.

    The diagonal term prices independent channel errors.  The low-rank term
    evaluates ``delta^T B^T B delta`` and therefore retains cross-channel error
    interactions that no elementwise reweighting can represent.  Both terms are
    trace-normalized, so ``curvature_mix`` changes geometry rather than scale.
    """

    if not 0 <= curvature_mix <= 1:
        raise ValueError("curvature_mix must be in [0, 1]")
    if reference.shape != quantized.shape:
        raise ValueError(
            f"reference and quantized shapes differ: {reference.shape} vs {quantized.shape}"
        )
    if reference.ndim < 2:
        raise ValueError("hidden states must have at least token and channel dimensions")

    channels = reference.shape[-1]
    factor = normalize_curvature_factor(curvature_factor).to(
        device=quantized.device, dtype=torch.float32
    )
    if factor.shape[1] != channels:
        raise ValueError(
            f"curvature factor has {factor.shape[1]} channels, hidden state has {channels}"
        )

    diagonal_losses = _valid_token_losses(
        reference, quantized, channel_price, attention_mask=None
    )
    delta = quantized.float() - reference.float()
    projected = torch.einsum("...d,rd->...r", delta, factor)
    low_rank_losses = projected.square().sum(dim=-1) / channels
    token_losses = (
        (1.0 - curvature_mix) * diagonal_losses.reshape(low_rank_losses.shape)
        + curvature_mix * low_rank_losses
    )

    if attention_mask is not None:
        mask = attention_mask.to(device=token_losses.device)
        while mask.ndim > token_losses.ndim and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if mask.shape != token_losses.shape:
            try:
                mask = torch.broadcast_to(mask, token_losses.shape)
            except RuntimeError as exc:
                raise ValueError(
                    f"attention mask {mask.shape} cannot broadcast to token loss {token_losses.shape}"
                ) from exc
        token_losses = token_losses[mask.bool()]
    else:
        token_losses = token_losses.reshape(-1)

    if token_losses.numel() == 0:
        zero = delta.sum() * 0.0
        return PropagationLossOutput(zero, zero, zero, 0)
    mean_loss = token_losses.mean()
    return PropagationLossOutput(mean_loss, mean_loss, mean_loss, int(token_losses.numel()))


def propagation_adjoint_loss(
    reference: torch.Tensor,
    quantized: torch.Tensor,
    positions: torch.Tensor,
    adjoint_factor: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    adjoint_mix: float = 0.1,
) -> PropagationLossOutput:
    r"""Match a trajectory-conditioned first-order output response.

    For a sampled teacher score ``s`` and block hidden perturbation ``delta``,
    the local response is

    ``Delta s ~= sum_t <grad_{h_t} s, delta h_t>``.

    Unlike a layer-averaged Fisher metric, the stored adjoint retains the
    calibration example, token position, cross-token sum, and cross-channel
    direction.  Factors are expected to have unit mean-square energy per
    example, which makes the squared response comparable to hidden MSE.
    """

    if not 0 <= adjoint_mix <= 1:
        raise ValueError("adjoint_mix must be in [0, 1]")
    if reference.shape != quantized.shape:
        raise ValueError(
            f"reference and quantized shapes differ: {reference.shape} vs {quantized.shape}"
        )
    if reference.ndim != 3:
        raise ValueError("trajectory adjoint loss requires [batch, tokens, channels] hidden states")

    positions = torch.as_tensor(positions, dtype=torch.long, device=quantized.device)
    factor = torch.as_tensor(adjoint_factor, dtype=torch.float32, device=quantized.device)
    if positions.ndim != 2:
        raise ValueError("adjoint positions must have shape [batch, selected_tokens]")
    if factor.ndim != 3:
        raise ValueError("adjoint factor must have shape [batch, selected_tokens, channels]")
    if factor.shape[:2] != positions.shape:
        raise ValueError(
            f"adjoint positions {positions.shape} and factor {factor.shape} disagree"
        )
    if factor.shape[0] != reference.shape[0] or factor.shape[2] != reference.shape[2]:
        raise ValueError(
            f"adjoint factor {factor.shape} is incompatible with hidden states {reference.shape}"
        )
    if torch.any(positions < 0) or torch.any(positions >= reference.shape[1]):
        raise ValueError("adjoint positions are outside the hidden-state sequence")
    if not torch.isfinite(factor).all():
        raise ValueError("adjoint factor contains NaN or Inf")

    delta = quantized.float() - reference.float()
    gather_index = positions.unsqueeze(-1).expand(-1, -1, delta.shape[-1])
    selected_delta = torch.gather(delta, dim=1, index=gather_index)
    response = (selected_delta * factor).sum(dim=(1, 2))
    response = response / math.sqrt(factor.shape[1] * factor.shape[2])
    response_loss = response.square().mean()

    anchor_losses = _valid_token_losses(
        reference,
        quantized,
        torch.ones(reference.shape[-1], device=quantized.device),
        attention_mask,
    )
    if anchor_losses.numel() == 0:
        zero = delta.sum() * 0.0
        return PropagationLossOutput(zero, zero, zero, 0)
    anchor = anchor_losses.mean()
    total = (1.0 - adjoint_mix) * anchor + adjoint_mix * response_loss
    return PropagationLossOutput(
        total,
        anchor,
        response_loss,
        int(anchor_losses.numel()),
    )


def allocate_iteration_budget(
    layer_mass: Mapping[str, float],
    *,
    base_iters: int,
    strength: float = 0.5,
    min_ratio: float = 0.5,
    max_ratio: float = 1.5,
) -> dict[str, int]:
    """Allocate an approximately fixed total iteration budget by layer risk.

    The geometric interpolation ``mass ** strength`` avoids a few extreme
    Fisher masses consuming the full budget.  Integer rounding is corrected so
    the total equals ``base_iters * number_of_layers`` whenever feasible.
    """

    if base_iters <= 0:
        raise ValueError("base_iters must be positive")
    if not layer_mass:
        return {}
    if strength < 0:
        raise ValueError("strength must be non-negative")
    if not 0 < min_ratio <= 1 <= max_ratio:
        raise ValueError("budget ratios must satisfy 0 < min <= 1 <= max")

    names = list(layer_mass)
    masses = torch.tensor([float(layer_mass[name]) for name in names], dtype=torch.float64)
    if not torch.isfinite(masses).all() or torch.any(masses < 0):
        raise ValueError("layer masses must be finite and non-negative")
    masses = masses.clamp_min(torch.finfo(masses.dtype).tiny).pow(strength)
    ratios = masses / masses.mean()
    ratios = ratios.clamp(min=min_ratio, max=max_ratio)
    ratios = ratios * (len(names) / ratios.sum())

    raw = ratios * base_iters
    lower = max(1, math.floor(base_iters * min_ratio))
    upper = max(lower, math.ceil(base_iters * max_ratio))
    integer = torch.floor(raw).to(torch.int64).clamp(min=lower, max=upper)
    target = base_iters * len(names)

    fractions = raw - torch.floor(raw)
    while int(integer.sum()) < target:
        candidates = torch.nonzero(integer < upper, as_tuple=False).flatten()
        if candidates.numel() == 0:
            break
        idx = candidates[torch.argmax(fractions[candidates])]
        integer[idx] += 1
        fractions[idx] = -1
    while int(integer.sum()) > target:
        candidates = torch.nonzero(integer > lower, as_tuple=False).flatten()
        if candidates.numel() == 0:
            break
        idx = candidates[torch.argmin(fractions[candidates])]
        integer[idx] -= 1
        fractions[idx] = 2

    return {name: int(value) for name, value in zip(names, integer.tolist())}
