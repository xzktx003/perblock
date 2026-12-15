"""CPU-only Code-Pressure prior for cheap W3 block pre-screening.

This module deliberately avoids wrapper replays, VJP probes, checkpoint
materialisation, and CUDA assumptions.  It scores legal signed W3 +/-1 code
moves directly from already-available static tensors:

* integer codes and per-group scales,
* full-precision reference weights,
* a downstream/task weight cotangent,
* diagonal input energy, optionally split by folds.

The prior is a block-level gate, not a deployment edit solver.  Its output is a
deterministic summary that can shortlist blocks before the expensive TCAP/RIUB
candidate generation stage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from research_propagation.discrete_code_event_prior import expand_group_values, robust_fold_score


W3_QMIN = 0
W3_QMAX = 7


@dataclass(frozen=True)
class CodePressureAction:
    """One selected legal adjacent-code move in row/column coordinates."""

    row: int
    column: int
    group: int
    direction: int
    task_gain: float
    residual_gain: float
    joint_gain: float
    response_energy: float
    normalized_pressure: float
    lower_pressure_bound: float
    upper_pressure_bound: float


@dataclass(frozen=True)
class CodePressureSummary:
    """Deterministic block-level pressure summary for acquisition screening."""

    stable_score: float
    lower_pressure_bound: float
    upper_pressure_bound: float
    mean_fold_gain: float
    standard_error: float
    legal_actions: int
    positive_actions: int
    selected_actions: tuple[CodePressureAction, ...]
    selected_joint_gain: float
    selected_task_gain: float
    selected_residual_gain: float
    selected_response_energy: float
    activation_normalizer: float
    folds: int


def _as_cpu_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.detach().cpu()


def _validate_codes(codes: torch.Tensor, *, qmin: int, qmax: int) -> None:
    if codes.ndim != 2:
        raise ValueError("codes must be a matrix [out_features, in_features]")
    if codes.numel() and ((codes < qmin).any() or (codes > qmax).any()):
        raise ValueError(f"codes must be inside [{qmin}, {qmax}]")


def _prepare_fold_tensor(
    value: Any,
    *,
    name: str,
    out_features: int | None = None,
    in_features: int,
) -> torch.Tensor:
    tensor = _as_cpu_tensor(value, dtype=torch.float64)
    if name == "input_energy":
        if tensor.ndim == 1:
            if tensor.shape != (in_features,):
                raise ValueError("input_energy must have shape [in_features] or [folds, in_features]")
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 2:
            if tensor.shape[1] != in_features:
                raise ValueError("input_energy must have shape [in_features] or [folds, in_features]")
        else:
            raise ValueError("input_energy must have shape [in_features] or [folds, in_features]")
        if (tensor < 0).any():
            raise ValueError("input_energy must be nonnegative")
    else:
        assert out_features is not None
        if tensor.ndim == 2:
            if tensor.shape != (out_features, in_features):
                raise ValueError(f"{name} must have shape [out_features, in_features] or [folds, out_features, in_features]")
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3:
            if tensor.shape[1:] != (out_features, in_features):
                raise ValueError(f"{name} must have shape [out_features, in_features] or [folds, out_features, in_features]")
        else:
            raise ValueError(f"{name} must have shape [out_features, in_features] or [folds, out_features, in_features]")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


def _broadcast_folds(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    fold_count = max(int(t.shape[0]) for t in tensors)
    expanded = []
    for tensor in tensors:
        if tensor.shape[0] == fold_count:
            expanded.append(tensor)
        elif tensor.shape[0] == 1:
            expanded.append(tensor.expand((fold_count, *tensor.shape[1:])))
        else:
            raise ValueError("fold dimensions must match or be singleton")
    return tuple(expanded)


def _zero_grid(
    zeros: Any | None,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
) -> torch.Tensor:
    if zeros is None:
        return torch.zeros((out_features, in_features), dtype=torch.float64)
    return expand_group_values(
        zeros, out_features=out_features, in_features=in_features, group_size=group_size
    ).to(torch.float64)


def legal_signed_code_pressure(
    codes: Any,
    scales: Any,
    fp_weight: Any,
    weight_gradient: Any,
    input_energy: Any,
    *,
    zeros: Any | None = None,
    group_size: int = 128,
    budget: int | None = None,
    reconstruction_weight: float = 1.0,
    standard_error_weight: float = 1.0,
    eps: float = 1e-12,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
) -> CodePressureSummary:
    """Score a block using only legal W3 +/-1 moves and diagonal statistics.

    ``weight_gradient`` may be a single cotangent matrix or a fold stack.
    ``input_energy`` may be a single vector or a fold stack.  Fold stacks are
    aggregated conservatively by subtracting a standard-error term from the mean
    selected pressure.

    The action pressure is:

    ``task_gain + reconstruction_weight * diagonal_residual_gain``

    where ``task_gain = -<grad, delta_w>`` and the residual term is the exact
    improvement of the diagonal reconstruction surrogate used by
    ``anchor_code_repair.neighbour_scores``.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if not math.isfinite(float(reconstruction_weight)) or reconstruction_weight < 0:
        raise ValueError("reconstruction_weight must be finite and nonnegative")
    if not math.isfinite(float(standard_error_weight)) or standard_error_weight < 0:
        raise ValueError("standard_error_weight must be finite and nonnegative")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if qmin >= qmax:
        raise ValueError("qmin must be smaller than qmax")

    code_grid = _as_cpu_tensor(codes, dtype=torch.int64)
    _validate_codes(code_grid, qmin=qmin, qmax=qmax)
    out_features, in_features = code_grid.shape
    if in_features % group_size:
        raise ValueError("in_features must be divisible by group_size")
    if budget is None:
        budget = code_grid.numel()
    if budget < 0 or budget > code_grid.numel():
        raise ValueError("budget must be inside [0, codes.numel()]")

    scale_grid = expand_group_values(
        scales, out_features=out_features, in_features=in_features, group_size=group_size
    ).to(torch.float64)
    if not torch.isfinite(scale_grid).all() or (scale_grid == 0).any():
        raise ValueError("scales must be finite and nonzero")

    fp = _as_cpu_tensor(fp_weight, dtype=torch.float64)
    if fp.shape != code_grid.shape or not torch.isfinite(fp).all():
        raise ValueError("fp_weight must be finite and match codes shape")
    zero = _zero_grid(zeros, out_features=out_features, in_features=in_features, group_size=group_size)
    current_weight = scale_grid * (code_grid.to(torch.float64) - zero)
    residual = current_weight - fp

    gradient = _prepare_fold_tensor(
        weight_gradient,
        name="weight_gradient",
        out_features=out_features,
        in_features=in_features,
    )
    energy = _prepare_fold_tensor(input_energy, name="input_energy", in_features=in_features)
    gradient, energy = _broadcast_folds(gradient, energy)
    folds = int(gradient.shape[0])

    best_pressure = torch.full((out_features, in_features), -torch.inf, dtype=torch.float64)
    best_direction = torch.zeros((out_features, in_features), dtype=torch.int8)
    best_task_mean = torch.zeros((out_features, in_features), dtype=torch.float64)
    best_residual_mean = torch.zeros((out_features, in_features), dtype=torch.float64)
    best_joint_mean = torch.zeros((out_features, in_features), dtype=torch.float64)
    best_response_mean = torch.zeros((out_features, in_features), dtype=torch.float64)
    best_lower = torch.zeros((out_features, in_features), dtype=torch.float64)
    best_upper = torch.zeros((out_features, in_features), dtype=torch.float64)
    legal_actions = 0

    for direction in (-1, 1):
        legal = (code_grid + direction >= qmin) & (code_grid + direction <= qmax)
        legal_actions += int(legal.sum().item())
        delta_w = scale_grid * float(direction)
        task_gain = -gradient * delta_w.unsqueeze(0)
        residual_gain = -(
            2.0 * residual.unsqueeze(0) * delta_w.unsqueeze(0) + delta_w.square().unsqueeze(0)
        ) * energy.unsqueeze(1)
        response_energy = delta_w.square().unsqueeze(0) * energy.unsqueeze(1)
        joint_gain = task_gain + float(reconstruction_weight) * residual_gain

        mean_joint = joint_gain.mean(dim=0)
        if folds > 1:
            se = joint_gain.std(dim=0, unbiased=True) / math.sqrt(folds)
        else:
            se = torch.zeros_like(mean_joint)
        lower = mean_joint - float(standard_error_weight) * se
        upper = mean_joint + float(standard_error_weight) * se
        response_mean = response_energy.mean(dim=0).clamp_min(0.0)
        normalized = lower / torch.sqrt(response_mean + eps)

        # Residual-directed filter: a move must improve the diagonal
        # reconstruction surrogate on average, then the stable normalized
        # pressure decides ranking.
        valid = legal & (residual_gain.mean(dim=0) > 0.0) & (normalized > best_pressure)
        best_pressure = torch.where(valid, normalized, best_pressure)
        best_direction = torch.where(valid, torch.full_like(best_direction, direction), best_direction)
        best_task_mean = torch.where(valid, task_gain.mean(dim=0), best_task_mean)
        best_residual_mean = torch.where(valid, residual_gain.mean(dim=0), best_residual_mean)
        best_joint_mean = torch.where(valid, mean_joint, best_joint_mean)
        best_response_mean = torch.where(valid, response_mean, best_response_mean)
        best_lower = torch.where(valid, lower, best_lower)
        best_upper = torch.where(valid, upper, best_upper)

    positive = torch.isfinite(best_pressure) & (best_pressure > 0.0)
    positive_actions = int(positive.sum().item())
    ranked = torch.argsort(torch.where(positive, best_pressure, torch.zeros_like(best_pressure)).flatten(), descending=True, stable=True)
    ranked = ranked[positive.flatten()[ranked]][:budget]

    selected_fold_gains: list[float] = []
    selected_actions: list[CodePressureAction] = []
    if ranked.numel():
        rows = torch.div(ranked, in_features, rounding_mode="floor")
        cols = ranked % in_features
        for row_t, col_t in zip(rows.tolist(), cols.tolist()):
            group = int(col_t // group_size)
            direction = int(best_direction[row_t, col_t].item())
            selected_actions.append(
                CodePressureAction(
                    row=int(row_t),
                    column=int(col_t),
                    group=group,
                    direction=direction,
                    task_gain=float(best_task_mean[row_t, col_t].item()),
                    residual_gain=float(best_residual_mean[row_t, col_t].item()),
                    joint_gain=float(best_joint_mean[row_t, col_t].item()),
                    response_energy=float(best_response_mean[row_t, col_t].item()),
                    normalized_pressure=float(best_pressure[row_t, col_t].item()),
                    lower_pressure_bound=float(best_lower[row_t, col_t].item()),
                    upper_pressure_bound=float(best_upper[row_t, col_t].item()),
                )
            )

        for fold in range(folds):
            total = 0.0
            for action in selected_actions:
                delta_w = float(scale_grid[action.row, action.column].item()) * float(action.direction)
                task = -float(gradient[fold, action.row, action.column].item()) * delta_w
                residual_part = -(
                    2.0 * float(residual[action.row, action.column].item()) * delta_w + delta_w * delta_w
                ) * float(energy[fold, action.column].item())
                total += task + float(reconstruction_weight) * residual_part
            selected_fold_gains.append(total)
    else:
        selected_fold_gains = [0.0 for _ in range(folds)]

    robust = robust_fold_score(
        selected_fold_gains,
        standard_error_weight=standard_error_weight,
        min_events=1 if budget else 0,
        event_count=len(selected_actions),
        event_penalty_weight=0.0,
    )
    selected_task = float(sum(action.task_gain for action in selected_actions))
    selected_residual = float(sum(action.residual_gain for action in selected_actions))
    selected_joint = float(sum(action.joint_gain for action in selected_actions))
    selected_response = float(sum(action.response_energy for action in selected_actions))
    activation_normalizer = float(math.sqrt(max(selected_response, 0.0) + eps))
    lower_bound = float(robust.score)
    upper_bound = float(robust.mean_gain + float(standard_error_weight) * robust.standard_error)
    stable_score = float(lower_bound / activation_normalizer)

    return CodePressureSummary(
        stable_score=stable_score,
        lower_pressure_bound=lower_bound,
        upper_pressure_bound=upper_bound,
        mean_fold_gain=float(robust.mean_gain),
        standard_error=float(robust.standard_error),
        legal_actions=legal_actions,
        positive_actions=positive_actions,
        selected_actions=tuple(selected_actions),
        selected_joint_gain=selected_joint,
        selected_task_gain=selected_task,
        selected_residual_gain=selected_residual,
        selected_response_energy=selected_response,
        activation_normalizer=activation_normalizer,
        folds=folds,
    )


__all__ = [
    "CodePressureAction",
    "CodePressureSummary",
    "W3_QMAX",
    "W3_QMIN",
    "legal_signed_code_pressure",
]
