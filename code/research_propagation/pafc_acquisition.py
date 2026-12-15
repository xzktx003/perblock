"""Linearized parent-acceptance feasibility certificates.

PAFC asks whether one shared quantizer-parameter displacement can satisfy
all frozen calibration-fold constraints inside a normalized trust region. It
is a local feasibility test, not a guarantee about a nonlinear parent run.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Sequence

import numpy as np
import torch


GradientRow = Sequence[torch.Tensor | None]


@dataclass(frozen=True)
class FeasibilityCertificate:
    """Minimum normalized RMS displacement for the linearized constraints."""

    linearly_feasible: bool
    feasible_at_trust_radius: bool
    minimum_normalized_rms: float | None
    trust_radius: float
    solver_success: bool
    active_constraint_count: int
    normalized_constraint_slack: tuple[float, ...]


def _validate_inputs(
    task_gradients: Sequence[GradientRow],
    base_loss_deltas: Sequence[float],
    parameter_radii: Sequence[float],
    parameter_numels: Sequence[int],
    margin: float,
    trust_radius: float,
) -> None:
    if len(task_gradients) < 2 or len(task_gradients) != len(base_loss_deltas):
        raise ValueError("at least two task folds with matching base deltas are required")
    if not parameter_radii or len(parameter_radii) != len(parameter_numels):
        raise ValueError("parameter radii and parameter sizes must be non-empty and aligned")
    if any(len(row) != len(parameter_radii) for row in task_gradients):
        raise ValueError("every task gradient row must match the parameter layout")
    if any(not math.isfinite(float(value)) for value in base_loss_deltas):
        raise ValueError("base loss deltas must be finite")
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("margin must be finite and non-negative")
    if not math.isfinite(trust_radius) or trust_radius <= 0.0:
        raise ValueError("trust radius must be finite and positive")
    if any(not math.isfinite(float(radius)) or radius <= 0.0 for radius in parameter_radii):
        raise ValueError("parameter radii must be finite and positive")
    if any(int(numel) <= 0 for numel in parameter_numels):
        raise ValueError("parameter sizes must be positive")

    for parameter_index in range(len(parameter_radii)):
        reference_shape = None
        reference_device = None
        for row in task_gradients:
            gradient = row[parameter_index]
            if gradient is None:
                continue
            if not isinstance(gradient, torch.Tensor):
                raise TypeError("gradient entries must be tensors or None")
            if reference_shape is None:
                reference_shape = gradient.shape
                reference_device = gradient.device
            elif gradient.shape != reference_shape:
                raise ValueError("gradient shape mismatch")
            elif gradient.device != reference_device:
                raise ValueError("gradient device mismatch")
            if gradient.numel() != int(parameter_numels[parameter_index]):
                raise ValueError("gradient and parameter size mismatch")
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError("non-finite quantizer gradient")


def _task_gram(
    task_gradients: Sequence[GradientRow],
    parameter_radii: Sequence[float],
    parameter_numels: Sequence[int],
) -> np.ndarray:
    """Build C H^-1 C^T in fold space, without flattening all parameters."""

    task_count = len(task_gradients)
    total_numel = float(sum(parameter_numels))
    gram = np.zeros((task_count, task_count), dtype=np.float64)
    for parameter_index, radius in enumerate(parameter_radii):
        reference = next(
            (
                row[parameter_index]
                for row in task_gradients
                if row[parameter_index] is not None
            ),
            None,
        )
        if reference is None:
            continue
        gradients = torch.stack(
            [
                torch.zeros_like(reference, dtype=torch.float32).reshape(-1)
                if row[parameter_index] is None
                else row[parameter_index].detach().float().reshape(-1)
                for row in task_gradients
            ]
        )
        pairwise = gradients @ gradients.T
        gram += (
            pairwise.detach().cpu().numpy().astype(np.float64, copy=False)
            * total_numel
            * float(radius) ** 2
        )
        del gradients, pairwise
    gram = (gram + gram.T) * 0.5
    if not np.isfinite(gram).all():
        raise ValueError("non-finite task-gradient Gram matrix")
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    if float(eigenvalues.min()) < -max(float(eigenvalues.max()), 1.0) * 1e-5:
        raise ValueError("task-gradient Gram matrix is not positive semidefinite")
    return (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T


def _minimum_norm_multipliers(
    gram: np.ndarray,
    target: np.ndarray,
) -> tuple[bool, np.ndarray | None, bool]:
    """Solve the tiny dual QP by enumerating its active multiplier set."""

    from scipy.optimize import linprog

    scale = float(np.max(np.abs(gram)))
    if scale == 0.0:
        feasible = bool(np.all(target >= -1e-10))
        if not feasible:
            return False, None, True
        return True, np.zeros_like(target), True

    normalized_gram = gram / scale
    feasibility = linprog(
        np.zeros(target.size, dtype=np.float64),
        A_ub=normalized_gram,
        b_ub=target,
        bounds=[(None, None)] * target.size,
        method="highs",
    )
    if feasibility.status == 2:
        return False, None, True
    if not feasibility.success:
        return False, None, False

    count = target.size
    candidates: list[np.ndarray] = []
    tolerance = 1e-9 * max(float(np.max(np.abs(target))), 1e-12)
    for active_count in range(count + 1):
        for active in itertools.combinations(range(count), active_count):
            multipliers = np.zeros(count, dtype=np.float64)
            if active:
                active_array = np.asarray(active, dtype=np.int64)
                subgram = normalized_gram[np.ix_(active_array, active_array)]
                solved, _, _, _ = np.linalg.lstsq(
                    subgram,
                    -target[active_array],
                    rcond=1e-12,
                )
                if not np.isfinite(solved).all():
                    continue
                if float(np.max(np.abs(subgram @ solved + target[active_array]))) > tolerance:
                    continue
                if bool((solved < -tolerance).any()):
                    continue
                multipliers[active_array] = np.maximum(solved, 0.0)

            stationarity = normalized_gram @ multipliers + target
            inactive = np.ones(count, dtype=bool)
            if active:
                inactive[np.asarray(active, dtype=np.int64)] = False
            if bool((stationarity[inactive] < -tolerance).any()):
                continue
            if bool((np.abs(stationarity[~inactive]) > tolerance).any()):
                continue
            candidates.append(multipliers)

    if not candidates:
        return True, None, False
    multipliers = min(
        candidates,
        key=lambda row: float(row @ normalized_gram @ row),
    )
    return True, multipliers, True


def parent_acceptance_feasibility(
    task_gradients: Sequence[GradientRow],
    base_loss_deltas: Sequence[float],
    parameter_radii: Sequence[float],
    parameter_numels: Sequence[int],
    *,
    margin: float = 0.0,
    trust_radius: float = 1.0,
) -> FeasibilityCertificate:
    """Measure whether all linearized fold constraints fit one trust region.

    ``base_loss_deltas`` are the task-loss changes from the anchor to the
    quantized parent initialization. Each row in ``task_gradients`` is the
    derivative of its fold's anchor-linearized task loss with respect to the
    shared quantizer parameters. The normalized metric is the parameter-count
    average of squared changes divided by each parameter group's radius.
    """

    _validate_inputs(
        task_gradients,
        base_loss_deltas,
        parameter_radii,
        parameter_numels,
        margin,
        trust_radius,
    )
    target = -np.asarray(base_loss_deltas, dtype=np.float64) - float(margin)
    gram = _task_gram(task_gradients, parameter_radii, parameter_numels)
    linearly_feasible, multipliers, solver_success = _minimum_norm_multipliers(gram, target)
    if not linearly_feasible or multipliers is None:
        return FeasibilityCertificate(
            linearly_feasible=linearly_feasible,
            feasible_at_trust_radius=False,
            minimum_normalized_rms=None,
            trust_radius=float(trust_radius),
            solver_success=solver_success,
            active_constraint_count=0,
            normalized_constraint_slack=(),
        )

    gram_scale = float(np.max(np.abs(gram)))
    if gram_scale == 0.0:
        required_rms = 0.0
        predicted_response = np.zeros_like(target)
    else:
        normalized_gram = gram / gram_scale
        squared_rms = max(float(multipliers @ normalized_gram @ multipliers) / gram_scale, 0.0)
        required_rms = math.sqrt(squared_rms)
        # The dual multipliers use the normalized Gram; C delta = -K lambda.
        predicted_response = -(normalized_gram @ multipliers)

    slack = target - predicted_response
    return FeasibilityCertificate(
        linearly_feasible=True,
        feasible_at_trust_radius=required_rms <= float(trust_radius) + 1e-10,
        minimum_normalized_rms=required_rms,
        trust_radius=float(trust_radius),
        solver_success=solver_success,
        active_constraint_count=int(np.count_nonzero(np.abs(slack) <= 1e-6)),
        normalized_constraint_slack=tuple(float(value) for value in slack),
    )
