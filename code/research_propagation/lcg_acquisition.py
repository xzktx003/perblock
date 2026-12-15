"""SignSGD-aligned, one-step reachable-cone acquisition for LOQ probes.

For reconstruction gradient ``r_j``, the first SignSGD step is represented by
the feasible ray ``-D sign(r_j)``.  A convex mixture of these rays and a no-op
has displacement ``-D sum_j w_j sign(r_j)``, where ``w >= 0`` and ``sum(w) <=
1``.  The score maximizes the empirical mean task-loss decrease minus a
standard-error penalty over that small simplex.  This is an acquisition
heuristic for a one-step feasible cone, not a model of a full optimizer run.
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
class ReachableConeScore:
    """Robust first-order gains and the selected convex-combination weights."""

    score: float
    mean_gain: float
    standard_error: float
    selected_direction_weights: tuple[float, ...]
    segment_gains: tuple[float, ...]
    cone_rank: int
    cone_condition_number: float
    solver_success: bool


def _as_finite_vector(values: Sequence[float], *, name: str, expected_length: int) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence")
    if vector.shape[0] != expected_length:
        raise ValueError(f"{name} length must match task segment count")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _validate_gradients(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
    update_budget: float,
    uncertainty_scale: float,
) -> None:
    if len(consumer_gradients) < 2 or len(reconstruction_gradients) < 2:
        raise ValueError("at least two task and reconstruction segments are required")
    if not radii:
        raise ValueError("at least one quantizer parameter is required")
    if not math.isfinite(update_budget) or not 0.0 < update_budget <= 1.0:
        raise ValueError("update_budget must be in (0, 1] for a convex one-step hull")
    if not math.isfinite(uncertainty_scale) or uncertainty_scale < 0.0:
        raise ValueError("uncertainty_scale must be finite and non-negative")
    if any(not math.isfinite(radius) or radius < 0.0 for radius in radii):
        raise ValueError("radii must be finite and non-negative")

    all_rows = [*consumer_gradients, *reconstruction_gradients]
    if any(len(row) != len(radii) for row in all_rows):
        raise ValueError("gradient and radius sequences must have equal length")

    for parameter_index in range(len(radii)):
        reference_shape = None
        reference_device = None
        for row in all_rows:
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
            if not torch.isfinite(gradient).all():
                raise ValueError("non-finite quantizer gradient")


def _direction_statistics(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Build task-by-ray gains and the small ray Gram without flattening a block."""

    task_count = len(consumer_gradients)
    ray_count = len(reconstruction_gradients)
    gains = np.zeros((task_count, ray_count), dtype=np.float64)
    ray_gram = np.zeros((ray_count, ray_count), dtype=np.float64)

    for parameter_index, radius in enumerate(radii):
        if radius == 0.0:
            continue
        reference = next(
            (
                row[parameter_index]
                for row in [*consumer_gradients, *reconstruction_gradients]
                if row[parameter_index] is not None
            ),
            None,
        )
        if reference is None:
            continue

        consumers = torch.stack(
            [
                torch.zeros_like(reference).reshape(-1)
                if row[parameter_index] is None
                else row[parameter_index].detach().float().reshape(-1)
                for row in consumer_gradients
            ]
        )
        directions = torch.stack(
            [
                torch.zeros_like(reference).reshape(-1)
                if row[parameter_index] is None
                else torch.sign(row[parameter_index].detach().float()).reshape(-1)
                for row in reconstruction_gradients
            ]
        )
        parameter_gains = (consumers @ directions.T) * radius
        parameter_gram = (directions @ directions.T) * (radius * radius)
        gains += parameter_gains.detach().cpu().numpy().astype(np.float64, copy=False)
        ray_gram += parameter_gram.detach().cpu().numpy().astype(np.float64, copy=False)
        del consumers, directions, parameter_gains, parameter_gram

    if not np.isfinite(gains).all() or not np.isfinite(ray_gram).all():
        raise ValueError("non-finite reachable-direction statistics")
    return gains, ray_gram


def _projected_delta_statistics(
    consumer_gradients: Sequence[GradientRow],
    projected_parameter_deltas: GradientRow,
) -> tuple[np.ndarray, float]:
    """Return ``<consumer_gradient_s, Δφ>`` for a materialized parameter delta."""

    task_count = len(consumer_gradients)
    linear_deltas = np.zeros(task_count, dtype=np.float64)
    squared_norm = 0.0

    for parameter_index, parameter_delta in enumerate(projected_parameter_deltas):
        if parameter_delta is None:
            continue
        if not isinstance(parameter_delta, torch.Tensor):
            raise TypeError("projected parameter deltas must be tensors or None")
        if not torch.isfinite(parameter_delta).all():
            raise ValueError("non-finite projected parameter delta")
        delta_flat = parameter_delta.detach().float().reshape(-1)
        reference = next(
            (
                row[parameter_index]
                for row in consumer_gradients
                if row[parameter_index] is not None
            ),
            parameter_delta,
        )
        if reference.shape != parameter_delta.shape:
            raise ValueError("consumer gradient and projected delta shape mismatch")

        consumers = torch.stack(
            [
                torch.zeros_like(reference).reshape(-1)
                if row[parameter_index] is None
                else row[parameter_index].detach().float().reshape(-1)
                for row in consumer_gradients
            ]
        )
        parameter_linear_deltas = consumers @ delta_flat
        linear_deltas += parameter_linear_deltas.detach().cpu().numpy().astype(np.float64, copy=False)
        squared_norm += float((delta_flat @ delta_flat).detach().cpu().item())
        del delta_flat, consumers, parameter_linear_deltas

    if not np.isfinite(linear_deltas).all() or not math.isfinite(squared_norm):
        raise ValueError("non-finite single-ray statistics")
    return linear_deltas, squared_norm


def _validate_projected_delta_inputs(
    consumer_gradients: Sequence[GradientRow],
    projected_parameter_deltas: GradientRow,
    uncertainty_scale: float,
) -> None:
    if len(consumer_gradients) < 2:
        raise ValueError("at least two task segments are required")
    if not projected_parameter_deltas:
        raise ValueError("at least one projected quantizer parameter delta is required")
    if not math.isfinite(uncertainty_scale) or uncertainty_scale < 0.0:
        raise ValueError("uncertainty_scale must be finite and non-negative")
    if any(len(row) != len(projected_parameter_deltas) for row in consumer_gradients):
        raise ValueError("consumer gradient and projected delta sequences must have equal length")
    for parameter_index, parameter_delta in enumerate(projected_parameter_deltas):
        reference_shape = None
        reference_device = None
        if parameter_delta is not None:
            if not isinstance(parameter_delta, torch.Tensor):
                raise TypeError("projected parameter deltas must be tensors or None")
            reference_shape = parameter_delta.shape
            reference_device = parameter_delta.device
            if not torch.isfinite(parameter_delta).all():
                raise ValueError("non-finite projected parameter delta")
        for row in consumer_gradients:
            gradient = row[parameter_index]
            if gradient is None:
                continue
            if not isinstance(gradient, torch.Tensor):
                raise TypeError("gradient entries must be tensors or None")
            if reference_shape is None:
                reference_shape = gradient.shape
                reference_device = gradient.device
            elif gradient.shape != reference_shape:
                raise ValueError("consumer gradient and projected delta shape mismatch")
            elif gradient.device != reference_device:
                raise ValueError("consumer gradient and projected delta device mismatch")
            if not torch.isfinite(gradient).all():
                raise ValueError("non-finite quantizer gradient")


def _project_simplex_with_noop(weights: np.ndarray, budget: float) -> np.ndarray:
    projected = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total = float(projected.sum())
    if total > budget:
        projected *= budget / total
    return projected


def _robust_statistics(
    gains: np.ndarray, weights: np.ndarray, uncertainty_scale: float
) -> tuple[float, float, np.ndarray, float]:
    segment_gains = gains @ weights
    mean_gain = float(segment_gains.mean())
    if segment_gains.size > 1:
        standard_error = float(segment_gains.std(ddof=1) / math.sqrt(segment_gains.size))
    else:
        standard_error = 0.0
    return (
        mean_gain,
        standard_error,
        segment_gains,
        mean_gain - uncertainty_scale * standard_error,
    )


def _solve_weights(
    gains: np.ndarray,
    *,
    update_budget: float,
    uncertainty_scale: float,
) -> tuple[np.ndarray, bool]:
    """Solve the concave mean-minus-SE objective on a tiny nonnegative simplex."""

    task_count, ray_count = gains.shape
    mean_vector = gains.mean(axis=0)
    if np.all(mean_vector <= 0.0):
        # Every feasible non-no-op mixture has non-positive mean and a
        # non-negative uncertainty penalty, so the no-op is globally optimal.
        return np.zeros(ray_count, dtype=np.float64), True

    centered = gains - mean_vector[None, :]
    covariance_of_mean = centered.T @ centered / (task_count * (task_count - 1))
    covariance_of_mean = (covariance_of_mean + covariance_of_mean.T) * 0.5

    from scipy.optimize import minimize

    def objective(weights: np.ndarray) -> float:
        variance = max(float(weights @ covariance_of_mean @ weights), 0.0)
        return float(-mean_vector @ weights + uncertainty_scale * math.sqrt(variance))

    def gradient(weights: np.ndarray) -> np.ndarray:
        covariance_weights = covariance_of_mean @ weights
        variance = max(float(weights @ covariance_weights), 0.0)
        if variance <= 1e-30:
            # A valid subgradient choice at the norm's origin; non-positive
            # mean coordinates then correctly favor the feasible no-op.
            return -mean_vector.copy()
        return -mean_vector + uncertainty_scale * covariance_weights / math.sqrt(variance)

    starts = [np.zeros(ray_count, dtype=np.float64)]
    starts.extend(np.eye(ray_count, dtype=np.float64)[index] * update_budget for index in range(ray_count))
    starts.append(np.full(ray_count, update_budget / ray_count, dtype=np.float64))
    starts.extend(
        (np.eye(ray_count)[left] + np.eye(ray_count)[right]) * (update_budget / 2.0)
        for left, right in itertools.combinations(range(ray_count), 2)
    )

    best_weights = np.zeros(ray_count, dtype=np.float64)
    best_objective = 0.0
    successful = False
    for initial in starts:
        result = minimize(
            objective,
            initial,
            method="SLSQP",
            jac=gradient,
            bounds=[(0.0, update_budget)] * ray_count,
            constraints={
                "type": "ineq",
                "fun": lambda weights: update_budget - float(np.sum(weights)),
                "jac": lambda weights: -np.ones_like(weights),
            },
            options={"maxiter": 100, "ftol": 1e-10, "disp": False},
        )
        candidate = _project_simplex_with_noop(result.x, update_budget)
        value = objective(candidate)
        feasible = (
            np.isfinite(candidate).all()
            and float(candidate.sum()) <= update_budget + 1e-9
            and bool((candidate >= -1e-12).all())
        )
        if feasible and value < best_objective:
            best_objective = value
            best_weights = candidate
        successful = successful or (bool(result.success) and feasible)

    return best_weights, successful


def _cone_geometry(ray_gram: np.ndarray) -> tuple[int, float]:
    eigenvalues = np.linalg.eigvalsh((ray_gram + ray_gram.T) * 0.5)
    largest = max(float(eigenvalues[-1]), 0.0)
    tolerance = max(largest * max(ray_gram.shape) * np.finfo(np.float64).eps, 1e-24)
    positive = eigenvalues[eigenvalues > tolerance]
    rank = int(positive.size)
    if rank == 0:
        return 0, 0.0
    return rank, float(math.sqrt(largest / float(positive[0])))


def reachable_descent_cone_score(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
    *,
    update_budget: float = 1.0,
    uncertainty_scale: float = 1.0,
) -> ReachableConeScore:
    """Score a SignSGD one-step convex hull using task-segment mean minus SE.

    ``consumer_gradients[s]`` is the task-loss cotangent for task segment ``s``;
    ``reconstruction_gradients[j]`` is the candidate-generator loss gradient
    for source segment ``j``.  The two segment counts need not match.
    """

    _validate_gradients(
        consumer_gradients,
        reconstruction_gradients,
        radii,
        update_budget,
        uncertainty_scale,
    )
    gains, ray_gram = _direction_statistics(consumer_gradients, reconstruction_gradients, radii)
    weights, solver_success = _solve_weights(
        gains,
        update_budget=update_budget,
        uncertainty_scale=uncertainty_scale,
    )
    mean_gain, standard_error, segment_gains, robust_value = _robust_statistics(gains, weights, uncertainty_scale)
    if robust_value <= 0.0:
        weights = np.zeros_like(weights)
        mean_gain, standard_error, segment_gains, robust_value = _robust_statistics(gains, weights, uncertainty_scale)
    rank, condition_number = _cone_geometry(ray_gram)
    return ReachableConeScore(
        score=max(robust_value, 0.0),
        mean_gain=mean_gain,
        standard_error=standard_error,
        selected_direction_weights=tuple(float(value) for value in weights),
        segment_gains=tuple(float(value) for value in segment_gains),
        cone_rank=rank,
        cone_condition_number=condition_number,
        solver_success=solver_success,
    )


def single_ray_descent_score(
    consumer_gradients: Sequence[GradientRow],
    projected_parameter_deltas: GradientRow,
    base_loss_deltas: Sequence[float],
    *,
    uncertainty_scale: float = 1.0,
) -> ReachableConeScore:
    """Score a candidate-free projected single-ray quantizer displacement.

    ``projected_parameter_deltas`` is the already materialized ``Δφ=φ'-φ`` from
    the caller's temporary direct SignSGD step and QDQ projection.  For each
    task fold ``s`` this returns ``-(base_loss_delta_s + <c_s, Δφ>)`` and
    aggregates those fold gains by mean minus an unbiased standard-error
    penalty.  This helper does not construct, project, or update the ray.
    """

    _validate_projected_delta_inputs(
        consumer_gradients,
        projected_parameter_deltas,
        uncertainty_scale,
    )
    deltas = _as_finite_vector(
        base_loss_deltas,
        name="base_loss_deltas",
        expected_length=len(consumer_gradients),
    )
    linear_deltas, squared_norm = _projected_delta_statistics(
        consumer_gradients,
        projected_parameter_deltas,
    )
    segment_gains = -(deltas + linear_deltas)
    mean_gain = float(segment_gains.mean())
    if segment_gains.size > 1:
        standard_error = float(segment_gains.std(ddof=1) / math.sqrt(segment_gains.size))
    else:
        standard_error = 0.0
    score = float(mean_gain - uncertainty_scale * standard_error)
    if not all(math.isfinite(value) for value in (mean_gain, standard_error, score)):
        raise ValueError("non-finite single-ray score")
    cone_rank = 1 if squared_norm > 0.0 else 0
    return ReachableConeScore(
        score=score,
        mean_gain=mean_gain,
        standard_error=standard_error,
        selected_direction_weights=(1.0,),
        segment_gains=tuple(float(value) for value in segment_gains),
        cone_rank=cone_rank,
        cone_condition_number=1.0 if cone_rank else 0.0,
        solver_success=True,
    )
