"""Vectorized Code-Pressure prior for W3 Gate-0 screening.

This module keeps the scoring definition of :mod:`code_pressure_prior` but
removes its CPU float64 full-matrix bottleneck.  The fast path evaluates legal
adjacent W3 code moves with torch tensor operations on the caller-selected
device, then optionally keeps only the top-R module actions before the final
budget aggregation.

The approximation is deliberately auditable:

* with ``candidate_budget=None`` or a budget covering every coordinate, the
  selected actions should match ``legal_signed_code_pressure`` up to float32
  rounding;
* with ``candidate_budget`` smaller than the module, the returned audit reports
  how much of the positive action mass was covered and the best omitted score.

No wrapper replay, quantizer VJP, checkpoint materialisation, or validation
quality is performed here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

from research_propagation.code_pressure_prior import (
    CodePressureAction,
    CodePressureSummary,
    W3_QMAX,
    W3_QMIN,
)
from research_propagation.discrete_code_event_prior import expand_group_values, robust_fold_score


@dataclass(frozen=True)
class FastCodePressureResult:
    """Fast module score plus explicit approximation/coverage audit."""

    summary: CodePressureSummary
    audit: dict[str, float | int | bool | str]


def _as_device_tensor(
    value: Any,
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.detach()


def _validate_codes(codes: torch.Tensor, *, qmin: int, qmax: int) -> None:
    if codes.ndim != 2:
        raise ValueError("codes must be a matrix [out_features, in_features]")
    if codes.numel() and ((codes < qmin).any() or (codes > qmax).any()):
        raise ValueError(f"codes must be inside [{qmin}, {qmax}]")


def _prepare_fold_tensor(
    value: Any,
    *,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    out_features: int | None = None,
    in_features: int,
) -> torch.Tensor:
    tensor = _as_device_tensor(value, device=device, dtype=dtype)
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
    expanded: list[torch.Tensor] = []
    for tensor in tensors:
        if tensor.shape[0] == fold_count:
            expanded.append(tensor)
        elif tensor.shape[0] == 1:
            expanded.append(tensor.expand((fold_count, *tensor.shape[1:])))
        else:
            raise ValueError("fold dimensions must match or be singleton")
    return tuple(expanded)


def _expand_group_values_on_device(
    value: Any,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    expanded = expand_group_values(
        value,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
    )
    return expanded.to(device=device, dtype=dtype)


def _stable_descending_positive_indices(
    scores: torch.Tensor,
    positive: torch.Tensor,
    *,
    limit: int,
) -> torch.Tensor:
    """Return positive flat indices sorted by score desc then index asc.

    ``torch.argsort(..., stable=True)`` is deterministic and gives the same tie
    rule as the original CPU implementation.  The sort is over a single vector
    and runs on the tensor device; no Python per-coordinate loop is involved.
    """

    if limit <= 0 or scores.numel() == 0:
        return torch.empty(0, device=scores.device, dtype=torch.long)
    safe_scores = torch.where(positive, scores, torch.zeros_like(scores)).flatten()
    positive_flat = positive.flatten()
    # A full stable sort over a 50M-coordinate qlinear dominates the real
    # Gate-0 wall clock.  Use topk for the common strict top-R case, and only
    # stable-sort the small retained set.  The exact/full case keeps the
    # reference tie rule.  At a cutoff tie, prefer the lowest flat indices so
    # the result remains deterministic without sorting the entire vector.
    if limit < safe_scores.numel():
        values, indices = torch.topk(safe_scores, k=limit, largest=True, sorted=False)
        cutoff = values.min()
        if torch.isfinite(cutoff):
            strict = torch.nonzero((safe_scores > cutoff) & positive_flat, as_tuple=False).flatten()
            tied = torch.nonzero((safe_scores == cutoff) & positive_flat, as_tuple=False).flatten()
            need = max(0, limit - int(strict.numel()))
            indices = torch.cat((strict, tied[:need]), dim=0)
        else:
            indices = indices[positive_flat[indices]]
        order = torch.argsort(safe_scores[indices], descending=True, stable=True)
        return indices[order][:limit]
    ranked = torch.argsort(safe_scores, descending=True, stable=True)
    ranked = ranked[positive_flat[ranked]]
    return ranked[:limit]


def fast_legal_signed_code_pressure(
    codes: Any,
    scales: Any,
    fp_weight: Any,
    weight_gradient: Any,
    input_energy: Any,
    *,
    zeros: Any | None = None,
    group_size: int = 128,
    budget: int | None = None,
    candidate_budget: int | None = None,
    reconstruction_weight: float = 1.0,
    standard_error_weight: float = 1.0,
    eps: float = 1e-12,
    qmin: int = W3_QMIN,
    qmax: int = W3_QMAX,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> FastCodePressureResult:
    """Score legal W3 ``±1`` moves with a vectorized top-R prefilter.

    Parameters mirror ``legal_signed_code_pressure``.  ``candidate_budget`` is
    an optional module-level prefilter over coordinates after choosing each
    coordinate's better legal direction.  If it is ``None`` all positive
    coordinates are retained and the result is a float32 approximation of the
    reference CPU/double scorer.  If it is smaller than the number of positive
    coordinates, final block/fold scores are computed only on the retained
    top-R coordinates and the audit records coverage and best omitted pressure.

    Complexity:
    ``O(F * O * I)`` tensor arithmetic for ``F`` folds, ``O`` output rows and
    ``I`` input columns, plus one stable vector sort over positive coordinates.
    Memory is ``O(F * O * I)`` for fold gains; runners can call this per module
    inside backward hooks to avoid retaining dense gradients across modules.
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
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype must be torch.float32 or torch.float64")

    target_device = torch.device("cpu" if device is None else device)
    code_grid = _as_device_tensor(codes, device=target_device, dtype=torch.int64)
    _validate_codes(code_grid, qmin=qmin, qmax=qmax)
    out_features, in_features = code_grid.shape
    if in_features % group_size:
        raise ValueError("in_features must be divisible by group_size")
    numel = int(code_grid.numel())
    if budget is None:
        budget = numel
    if budget < 0 or budget > numel:
        raise ValueError("budget must be inside [0, codes.numel()]")
    if candidate_budget is not None and not (0 <= int(candidate_budget) <= numel):
        raise ValueError("candidate_budget must be inside [0, codes.numel()]")

    scale_grid = _expand_group_values_on_device(
        scales,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        device=target_device,
        dtype=dtype,
    )
    if not torch.isfinite(scale_grid).all() or (scale_grid == 0).any():
        raise ValueError("scales must be finite and nonzero")

    fp = _as_device_tensor(fp_weight, device=target_device, dtype=dtype)
    if fp.shape != code_grid.shape or not torch.isfinite(fp).all():
        raise ValueError("fp_weight must be finite and match codes shape")
    if zeros is None:
        zero_grid = torch.zeros((out_features, in_features), device=target_device, dtype=dtype)
    else:
        zero_grid = _expand_group_values_on_device(
            zeros,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
            device=target_device,
            dtype=dtype,
        )

    current_weight = scale_grid * (code_grid.to(dtype) - zero_grid)
    residual = current_weight - fp
    gradient = _prepare_fold_tensor(
        weight_gradient,
        name="weight_gradient",
        device=target_device,
        dtype=dtype,
        out_features=out_features,
        in_features=in_features,
    )
    energy = _prepare_fold_tensor(
        input_energy,
        name="input_energy",
        device=target_device,
        dtype=dtype,
        in_features=in_features,
    )
    gradient, energy = _broadcast_folds(gradient, energy)
    folds = int(gradient.shape[0])

    directions = torch.tensor([-1.0, 1.0], device=target_device, dtype=dtype)
    direction_int = directions.to(torch.int8)
    legal = (
        (code_grid.unsqueeze(0) + direction_int.view(2, 1, 1).to(torch.int64) >= qmin)
        & (code_grid.unsqueeze(0) + direction_int.view(2, 1, 1).to(torch.int64) <= qmax)
    )
    delta_w = scale_grid.unsqueeze(0) * directions.view(2, 1, 1)

    task_gain = -gradient.unsqueeze(0) * delta_w.unsqueeze(1)
    residual_gain = -(
        2.0 * residual.unsqueeze(0).unsqueeze(1) * delta_w.unsqueeze(1)
        + delta_w.square().unsqueeze(1)
    ) * energy.unsqueeze(0).unsqueeze(2)
    response_energy = delta_w.square().unsqueeze(1) * energy.unsqueeze(0).unsqueeze(2)
    joint_gain = task_gain + float(reconstruction_weight) * residual_gain

    mean_joint = joint_gain.mean(dim=1)
    if folds > 1:
        se = joint_gain.std(dim=1, unbiased=True) / math.sqrt(folds)
    else:
        se = torch.zeros_like(mean_joint)
    lower = mean_joint - float(standard_error_weight) * se
    upper = mean_joint + float(standard_error_weight) * se
    response_mean = response_energy.mean(dim=1).clamp_min(0.0)
    normalized = lower / torch.sqrt(response_mean + eps)
    residual_mean = residual_gain.mean(dim=1)
    valid_direction = legal & (residual_mean > 0.0)
    masked_normalized = torch.where(
        valid_direction,
        normalized,
        torch.full_like(normalized, -torch.inf),
    )
    best_pressure, best_dir_index = masked_normalized.max(dim=0)
    positive = torch.isfinite(best_pressure) & (best_pressure > 0.0)
    positive_actions = int(positive.sum().item())
    legal_actions = int(legal.sum().item())

    candidate_limit = positive_actions if candidate_budget is None else min(int(candidate_budget), positive_actions)
    candidate_indices = _stable_descending_positive_indices(
        best_pressure,
        positive,
        limit=candidate_limit,
    )
    retained_mask = torch.zeros_like(positive, dtype=torch.bool).flatten()
    retained_mask[candidate_indices] = True
    retained_mask = retained_mask.reshape_as(positive)
    selected_limit = min(int(budget), int(candidate_indices.numel()))
    ranked = _stable_descending_positive_indices(
        best_pressure,
        retained_mask,
        limit=selected_limit,
    )

    omitted_positive = positive & ~retained_mask
    if omitted_positive.any():
        best_omitted_pressure = float(best_pressure[omitted_positive].max().detach().cpu().item())
    else:
        best_omitted_pressure = float("-inf")
    positive_score_mass = float(best_pressure[positive].clamp_min(0.0).sum().detach().cpu().item())
    retained_score_mass = float(best_pressure[retained_mask].clamp_min(0.0).sum().detach().cpu().item())

    selected_actions: list[CodePressureAction] = []
    selected_fold_gains: list[float] = []
    if ranked.numel():
        rows = torch.div(ranked, in_features, rounding_mode="floor")
        cols = ranked % in_features
        for row_t, col_t in zip(rows.detach().cpu().tolist(), cols.detach().cpu().tolist()):
            dir_i = int(best_dir_index[row_t, col_t].detach().cpu().item())
            direction = int(direction_int[dir_i].detach().cpu().item())
            group = int(col_t // group_size)
            selected_actions.append(
                CodePressureAction(
                    row=int(row_t),
                    column=int(col_t),
                    group=group,
                    direction=direction,
                    task_gain=float(task_gain[dir_i, :, row_t, col_t].mean().detach().cpu().item()),
                    residual_gain=float(residual_gain[dir_i, :, row_t, col_t].mean().detach().cpu().item()),
                    joint_gain=float(mean_joint[dir_i, row_t, col_t].detach().cpu().item()),
                    response_energy=float(response_mean[dir_i, row_t, col_t].detach().cpu().item()),
                    normalized_pressure=float(best_pressure[row_t, col_t].detach().cpu().item()),
                    lower_pressure_bound=float(lower[dir_i, row_t, col_t].detach().cpu().item()),
                    upper_pressure_bound=float(upper[dir_i, row_t, col_t].detach().cpu().item()),
                )
            )
        for fold in range(folds):
            total = 0.0
            for action in selected_actions:
                dir_i = 0 if action.direction < 0 else 1
                total += float(joint_gain[dir_i, fold, action.row, action.column].detach().cpu().item())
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
    summary = CodePressureSummary(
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
    audit: dict[str, float | int | bool | str] = {
        "device": str(target_device),
        "dtype": str(dtype).replace("torch.", ""),
        "vectorized_direction_count": 2,
        "folds": folds,
        "coordinates": numel,
        "legal_signed_actions": legal_actions,
        "positive_coordinates": positive_actions,
        "candidate_budget": int(candidate_limit),
        "selected_budget": int(budget),
        "candidate_coverage_fraction": candidate_limit / max(positive_actions, 1),
        "retained_positive_score_mass": retained_score_mass,
        "total_positive_score_mass": positive_score_mass,
        "retained_score_mass_fraction": retained_score_mass / max(positive_score_mass, eps),
        "best_omitted_normalized_pressure": best_omitted_pressure,
        "is_exact_coordinate_prefilter": candidate_budget is None or candidate_limit >= positive_actions,
        "approximation": (
            "none_except_float_rounding"
            if candidate_budget is None or candidate_limit >= positive_actions
            else "top_r_coordinate_prefilter"
        ),
        "complexity": "O(folds*out_features*in_features) vector arithmetic plus one device stable sort",
    }
    return FastCodePressureResult(summary=summary, audit=audit)


__all__ = [
    "FastCodePressureResult",
    "fast_legal_signed_code_pressure",
]
