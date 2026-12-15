"""Discrete code-event prior for W3/G128 block acquisition.

The functions in this module are deliberately small CPU-safe building blocks:
they predict whether a first-order quantizer update is large enough to cross a
legal integer-code boundary, convert those code events into deployed weight
changes, and aggregate fold scores with conservative penalties.  They do not
train, write checkpoints, or assume CUDA availability.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


W3_QMIN = 0
W3_QMAX = 7
W3_GROUP_SIZE = 128


def _as_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert lists, numpy arrays, or tensors to a detached CPU tensor."""
    tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.detach().cpu()


def _validate_code_range(codes: torch.Tensor, qmin: int, qmax: int) -> None:
    if codes.numel() and ((codes < qmin).any() or (codes > qmax).any()):
        raise ValueError(f"codes must be inside [{qmin}, {qmax}]")


def nearest_w3_codes(values: Any, *, qmin: int = W3_QMIN, qmax: int = W3_QMAX) -> torch.Tensor:
    """Round normalized quantizer coordinates to legal W3 integer codes."""
    if qmin >= qmax:
        raise ValueError("qmin must be smaller than qmax")
    normalized = _as_tensor(values, dtype=torch.float32)
    if not torch.isfinite(normalized).all():
        raise ValueError("normalized code coordinates must be finite")
    return normalized.round().clamp(qmin, qmax).to(torch.int16)


def code_boundary_margin(
    values: Any, *, qmin: int = W3_QMIN, qmax: int = W3_QMAX
) -> torch.Tensor:
    """Return distance to the next rounding boundary in normalized code units.

    For an interior coordinate ``z`` whose deployed code is ``round(z)``, the
    nearest boundary is half a code away from the rounded integer.  Values far
    outside the legal W3 range are clipped first and therefore have zero margin
    for an already-saturated outward move.
    """
    codes = nearest_w3_codes(values, qmin=qmin, qmax=qmax).float()
    normalized = _as_tensor(values, dtype=torch.float32).clamp(qmin, qmax)
    return (0.5 - (normalized - codes).abs()).clamp_min(0.0)


def predicted_code_delta(
    values: Any,
    normalized_update: Any,
    *,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
    safety_margin: float = 0.0,
) -> torch.Tensor:
    """Predict one-step legal code events caused by a normalized update.

    ``values`` are pre-round normalized coordinates. ``normalized_update`` is
    the proposed change in the same coordinate system.  The output is an int8
    tensor in ``{-1, 0, +1}``; saturated outward moves and sub-boundary moves
    are returned as zero.  This keeps the prior faithful to the deployed W3
    endpoint rather than to a continuous surrogate.
    """
    if safety_margin < 0:
        raise ValueError("safety_margin must be nonnegative")
    current = nearest_w3_codes(values, qmin=qmin, qmax=qmax)
    update = _as_tensor(normalized_update, dtype=torch.float32)
    if update.shape != current.shape:
        raise ValueError("normalized_update must match values shape")
    if not torch.isfinite(update).all():
        raise ValueError("normalized_update must be finite")

    direction = torch.sign(update).to(torch.int16)
    crosses = update.abs() > (code_boundary_margin(values, qmin=qmin, qmax=qmax) + safety_margin)
    legal = (current + direction >= qmin) & (current + direction <= qmax)
    return torch.where(crosses & legal, direction, torch.zeros_like(direction)).to(torch.int8)


def expand_group_values(
    group_values: Any,
    *,
    out_features: int,
    in_features: int,
    group_size: int = W3_GROUP_SIZE,
) -> torch.Tensor:
    """Expand per-group values to a dense ``[out_features, in_features]`` grid.

    Both common orientations are accepted: ``[out, groups]`` and
    ``[groups, out]``.  Ambiguous square group tensors use ``[out, groups]``.
    """
    if group_size <= 0 or in_features % group_size:
        raise ValueError("in_features must be divisible by a positive group_size")
    groups = in_features // group_size
    values = _as_tensor(group_values, dtype=torch.float32)
    if values.shape == (out_features, groups):
        oriented = values
    elif values.shape == (groups, out_features):
        oriented = values.t().contiguous()
    else:
        raise ValueError(
            "group_values must have shape [out_features, groups] or [groups, out_features]"
        )
    if not torch.isfinite(oriented).all():
        raise ValueError("group values must be finite")
    return oriented.repeat_interleave(group_size, dim=1)


def dequantized_weight_delta(
    code_delta: Any,
    scales: Any,
    *,
    group_size: int = W3_GROUP_SIZE,
    current_codes: Any | None = None,
    zeros: Any | None = None,
    scale_delta: Any | None = None,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
) -> torch.Tensor:
    """Map legal code events to deployed weight changes.

    The base W3/G128 contribution is ``scale * delta_code``.  When a caller also
    has a predicted per-group scale change, the first-order term
    ``scale_delta * (code - zero)`` is included after expanding group values.
    """
    delta = _as_tensor(code_delta, dtype=torch.float32)
    if delta.ndim != 2:
        raise ValueError("code_delta must be a matrix [out_features, in_features]")
    if not torch.isfinite(delta).all() or not ((delta == -1) | (delta == 0) | (delta == 1)).all():
        raise ValueError("code_delta must contain only -1, 0, and +1")
    out_features, in_features = delta.shape
    expanded_scales = expand_group_values(
        scales, out_features=out_features, in_features=in_features, group_size=group_size
    )
    weight_delta = expanded_scales * delta

    if scale_delta is not None:
        if current_codes is None:
            raise ValueError("current_codes are required when scale_delta is provided")
        codes = _as_tensor(current_codes, dtype=torch.float32)
        if codes.shape != delta.shape:
            raise ValueError("current_codes must match code_delta shape")
        _validate_code_range(codes, qmin, qmax)
        if zeros is None:
            zero_grid = torch.zeros_like(codes)
        else:
            zero_grid = expand_group_values(
                zeros, out_features=out_features, in_features=in_features, group_size=group_size
            )
        expanded_scale_delta = expand_group_values(
            scale_delta, out_features=out_features, in_features=in_features, group_size=group_size
        )
        weight_delta = weight_delta + expanded_scale_delta * (codes - zero_grid)
    return weight_delta


def predicted_linear_response(inputs: Any, weight_delta: Any) -> torch.Tensor:
    """Return the response ``inputs @ weight_delta.T`` for calibration tokens."""
    x = _as_tensor(inputs, dtype=torch.float32)
    dw = _as_tensor(weight_delta, dtype=torch.float32)
    if x.ndim != 2 or dw.ndim != 2:
        raise ValueError("inputs and weight_delta must be matrices")
    if x.shape[1] != dw.shape[1]:
        raise ValueError("input width must match weight_delta input dimension")
    if not torch.isfinite(x).all() or not torch.isfinite(dw).all():
        raise ValueError("inputs and weight_delta must be finite")
    return x @ dw.t()


@dataclass(frozen=True)
class RobustFoldScore:
    """Conservative fold aggregation used by DCEP shortlist probes."""

    score: float
    mean_gain: float
    standard_error: float
    event_penalty: float
    concentration_penalty: float
    sign_penalty: float
    response_penalty: float
    folds: int


def robust_fold_score(
    fold_gains: Any,
    *,
    standard_error_weight: float = 1.0,
    min_events: int = 1,
    event_count: int | None = None,
    event_penalty_weight: float = 0.0,
    module_concentration: float = 0.0,
    concentration_weight: float = 0.0,
    sign_agreement: float = 1.0,
    sign_weight: float = 0.0,
    response_norm: float = 0.0,
    response_weight: float = 0.0,
) -> RobustFoldScore:
    """Aggregate fold-level gains with explicit conservative penalties.

    Larger scores are better.  Negative fold gains remain negative; no clipping
    is performed.  Penalties default to zero except the standard-error term.
    """
    gains = _as_tensor(fold_gains, dtype=torch.float64).flatten()
    if gains.numel() == 0:
        raise ValueError("at least one fold gain is required")
    if not torch.isfinite(gains).all():
        raise ValueError("fold gains must be finite")
    if standard_error_weight < 0:
        raise ValueError("standard_error_weight must be nonnegative")
    if min_events < 0:
        raise ValueError("min_events must be nonnegative")
    for name, value in {
        "event_penalty_weight": event_penalty_weight,
        "module_concentration": module_concentration,
        "concentration_weight": concentration_weight,
        "sign_agreement": sign_agreement,
        "sign_weight": sign_weight,
        "response_norm": response_norm,
        "response_weight": response_weight,
    }.items():
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if not 0.0 <= sign_agreement <= 1.0:
        raise ValueError("sign_agreement must be in [0, 1]")

    mean_gain = float(gains.mean().item())
    if gains.numel() > 1:
        standard_error = float((gains.std(unbiased=True) / math.sqrt(gains.numel())).item())
    else:
        standard_error = 0.0
    missing_events = max(0, min_events - int(event_count if event_count is not None else min_events))
    event_penalty = float(event_penalty_weight * missing_events)
    concentration_penalty = float(concentration_weight * max(0.0, module_concentration))
    sign_penalty = float(sign_weight * (1.0 - sign_agreement))
    response_penalty = float(response_weight * max(0.0, response_norm))
    score = (
        mean_gain
        - standard_error_weight * standard_error
        - event_penalty
        - concentration_penalty
        - sign_penalty
        - response_penalty
    )
    return RobustFoldScore(
        score=float(score),
        mean_gain=mean_gain,
        standard_error=standard_error,
        event_penalty=event_penalty,
        concentration_penalty=concentration_penalty,
        sign_penalty=sign_penalty,
        response_penalty=response_penalty,
        folds=int(gains.numel()),
    )
