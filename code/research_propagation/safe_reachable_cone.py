"""Safety-constrained optimizer over a reachable SignSGD direction cone.

The solver is intentionally small and standalone.  Candidate rays are the
actual one-step directions ``d_j = -D sign(r_j)``.  For each held-out fold
``s`` the caller supplies the first-order gain
``G[s, j] = <c_s, D sign(r_j)>`` and the current linearized task-loss delta
``b_s`` before applying any mixture.  A feasible mixture must satisfy

``b_s - (G w)_s <= margin`` for every fold, with ``w >= 0`` and
``sum(w) <= update_budget``.

Among feasible mixtures, the objective maximizes the mean fold gain minus a
standard-error penalty.  The no-op is part of the feasible set whenever the
starting deltas are already within the requested safety margin.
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
class SafeReachableConeSolution:
    """Immutable result for a safety-constrained reachable-cone solve."""

    feasible: bool
    solver_success: bool
    solver_status: str
    score: float
    mean_gain: float
    standard_error: float
    weights: tuple[float, ...]
    segment_gains: tuple[float, ...]
    segment_direction_gains: tuple[tuple[float, ...], ...]
    constraint_residuals: tuple[float, ...]
    mass_residual: float


def _as_finite_vector(values: object, *, name: str) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if vector.size == 0:
        raise ValueError(f"{name} must contain at least one fold")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _validate_inputs(
    gains: object,
    starting_deltas: object,
    margin: float,
    update_budget: float,
    uncertainty_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    gain_matrix = np.asarray(gains, dtype=np.float64)
    if gain_matrix.ndim != 2:
        raise ValueError("gains must be a two-dimensional fold-by-direction array")
    if gain_matrix.shape[0] == 0:
        raise ValueError("gains must contain at least one fold")
    if not np.isfinite(gain_matrix).all():
        raise ValueError("gains must contain only finite values")

    deltas = _as_finite_vector(starting_deltas, name="starting_deltas")
    if deltas.shape[0] != gain_matrix.shape[0]:
        raise ValueError("starting_deltas length must match gains fold count")
    if not math.isfinite(margin):
        raise ValueError("margin must be finite")
    if not math.isfinite(update_budget) or not 0.0 <= update_budget <= 1.0:
        raise ValueError("update_budget must be finite and in [0, 1]")
    if not math.isfinite(uncertainty_scale) or uncertainty_scale < 0.0:
        raise ValueError("uncertainty_scale must be finite and non-negative")
    return gain_matrix, deltas


def _statistics(
    gains: np.ndarray, weights: np.ndarray, uncertainty_scale: float
) -> tuple[float, float, np.ndarray, float]:
    segment_gains = gains @ weights
    mean_gain = float(segment_gains.mean())
    if segment_gains.size > 1:
        standard_error = float(segment_gains.std(ddof=1) / math.sqrt(segment_gains.size))
    else:
        standard_error = 0.0
    score = mean_gain - uncertainty_scale * standard_error
    return mean_gain, standard_error, segment_gains, float(score)


def _constraint_residuals(
    gains: np.ndarray, starting_deltas: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    # Historical field name kept for artifacts: entries are the predicted
    # per-fold loss deltas after applying the mixture.  A fold is safe when
    # this value is <= margin.
    return starting_deltas - gains @ weights


def _project_simplex_with_noop(weights: np.ndarray, budget: float) -> np.ndarray:
    projected = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    total = float(projected.sum())
    if total > budget:
        projected *= budget / total
    return projected


def _deterministic_starts(ray_count: int, budget: float) -> list[np.ndarray]:
    if ray_count == 0:
        return [np.zeros(0, dtype=np.float64)]
    eye = np.eye(ray_count, dtype=np.float64)
    starts = [np.zeros(ray_count, dtype=np.float64)]
    starts.extend(eye[index] * budget for index in range(ray_count))
    starts.append(np.full(ray_count, budget / ray_count, dtype=np.float64))
    starts.extend(
        (eye[left] + eye[right]) * (budget / 2.0)
        for left, right in itertools.combinations(range(ray_count), 2)
    )
    return starts


def _linear_feasibility(
    gains: np.ndarray,
    starting_deltas: np.ndarray,
    margin: float,
    update_budget: float,
    feasibility_tolerance: float,
) -> tuple[bool, bool, str, np.ndarray | None]:
    """Resolve simplex plus fold-linear feasibility before nonlinear scoring.

    Returns ``(solver_success, feasible, status, feasible_weights)``.  A
    correctly proven infeasible LP is a successful solve with ``feasible=False``;
    this keeps a valid rejection distinct from numerical solver failure.
    """

    ray_count = gains.shape[1]
    if ray_count == 0:
        weights = np.zeros(0, dtype=np.float64)
        feasible = bool((_constraint_residuals(gains, starting_deltas, weights) <= margin + feasibility_tolerance).all())
        return True, feasible, "lp_feasible" if feasible else "lp_infeasible", weights if feasible else None

    from scipy.optimize import linprog

    objective = np.zeros(ray_count, dtype=np.float64)
    # Constraints are:
    #   sum_j w_j <= update_budget
    #   starting_delta_s - (G w)_s <= margin
    # which is equivalent to -G_s w <= margin - starting_delta_s.
    a_ub = np.vstack([np.ones((1, ray_count), dtype=np.float64), -gains])
    b_ub = np.concatenate([[update_budget], margin - starting_deltas])
    try:
        result = linprog(
            objective,
            A_ub=a_ub,
            b_ub=b_ub,
            bounds=[(0.0, update_budget)] * ray_count,
            method="highs",
        )
    except Exception:
        return False, False, "lp_solver_failure", None

    if result.success:
        weights = _project_simplex_with_noop(result.x, update_budget)
        residuals = _constraint_residuals(gains, starting_deltas, weights)
        feasible = bool(
            (residuals <= margin + feasibility_tolerance).all()
            and float(weights.sum()) <= update_budget + feasibility_tolerance
            and (weights >= -feasibility_tolerance).all()
        )
        if feasible:
            return True, True, "lp_feasible", weights
        return False, False, "lp_solution_violates_constraints", None
    if result.status == 2:
        return True, False, "lp_infeasible", None
    return False, False, f"lp_solver_failure_status_{result.status}", None


def _validate_gradients(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
    base_loss_deltas: Sequence[float],
    update_budget: float,
    uncertainty_scale: float,
) -> np.ndarray:
    if len(consumer_gradients) == 0:
        raise ValueError("at least one task fold is required")
    if len(reconstruction_gradients) == 0:
        raise ValueError("at least one reconstruction direction is required")
    if not radii:
        raise ValueError("at least one quantizer parameter is required")
    deltas = _as_finite_vector(base_loss_deltas, name="base_loss_deltas")
    if deltas.shape[0] != len(consumer_gradients):
        raise ValueError("base_loss_deltas length must match task fold count")
    if not math.isfinite(update_budget) or not 0.0 <= update_budget <= 1.0:
        raise ValueError("update_budget must be finite and in [0, 1]")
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
    return deltas


def _direction_statistics(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
) -> np.ndarray:
    """Build fold-by-direction gains without materializing a whole block."""

    fold_count = len(consumer_gradients)
    ray_count = len(reconstruction_gradients)
    gains = np.zeros((fold_count, ray_count), dtype=np.float64)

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
        gains += parameter_gains.detach().cpu().numpy().astype(np.float64, copy=False)
        del consumers, directions, parameter_gains

    if not np.isfinite(gains).all():
        raise ValueError("non-finite reachable-direction statistics")
    return gains


def solve_safe_reachable_cone(
    gains: object,
    starting_deltas: object,
    *,
    margin: float = 0.0,
    update_budget: float = 1.0,
    uncertainty_scale: float = 1.0,
    feasibility_tolerance: float = 1e-8,
) -> SafeReachableConeSolution:
    """Optimize a safe convex mixture of reachable candidate directions.

    Parameters
    ----------
    gains:
        Fold-by-direction matrix ``G``.  Larger values mean larger first-order
        task-loss reduction on that fold.
    starting_deltas:
        Current per-fold linearized task-loss deltas ``b`` before applying a
        mixture.
    margin:
        Maximum allowed post-mixture fold delta.  A fold is safe when
        ``b_s - (G w)_s <= margin``.
    update_budget:
        Maximum mixture mass.  ``1.0`` recovers the full convex hull with no-op.
    uncertainty_scale:
        Non-negative multiplier on the standard error of fold gains.
    feasibility_tolerance:
        Numerical tolerance for reporting fold and simplex feasibility.
    """

    gains_array, deltas = _validate_inputs(gains, starting_deltas, margin, update_budget, uncertainty_scale)
    if not math.isfinite(feasibility_tolerance) or feasibility_tolerance < 0.0:
        raise ValueError("feasibility_tolerance must be finite and non-negative")

    fold_count, ray_count = gains_array.shape
    zero_weights = np.zeros(ray_count, dtype=np.float64)
    zero_residuals = _constraint_residuals(gains_array, deltas, zero_weights)
    noop_feasible = bool((zero_residuals <= margin + feasibility_tolerance).all())

    if ray_count == 0:
        mean_gain, standard_error, segment_gains, score = _statistics(
            gains_array, zero_weights, uncertainty_scale
        )
        feasible = noop_feasible
        return SafeReachableConeSolution(
            feasible=feasible,
            solver_success=True,
            solver_status="noop_feasible_no_directions" if feasible else "infeasible_no_directions",
            score=score,
            mean_gain=mean_gain,
            standard_error=standard_error,
            weights=tuple(),
            segment_gains=tuple(float(value) for value in segment_gains),
            segment_direction_gains=tuple(tuple(float(value) for value in row) for row in gains_array),
            constraint_residuals=tuple(float(value) for value in zero_residuals),
            mass_residual=update_budget,
        )

    lp_solver_success, lp_feasible, lp_status, lp_weights = _linear_feasibility(
        gains_array,
        deltas,
        margin,
        update_budget,
        feasibility_tolerance,
    )
    if not lp_solver_success or not lp_feasible:
        fallback_weights = zero_weights
        if lp_weights is not None:
            fallback_weights = _project_simplex_with_noop(lp_weights, update_budget)
        mean_gain, standard_error, segment_gains, score = _statistics(
            gains_array, fallback_weights, uncertainty_scale
        )
        residuals = _constraint_residuals(gains_array, deltas, fallback_weights)
        return SafeReachableConeSolution(
            feasible=False,
            solver_success=lp_solver_success,
            solver_status=lp_status,
            score=score,
            mean_gain=mean_gain,
            standard_error=standard_error,
            weights=tuple(float(value) for value in fallback_weights),
            segment_gains=tuple(float(value) for value in segment_gains),
            segment_direction_gains=tuple(tuple(float(value) for value in row) for row in gains_array),
            constraint_residuals=tuple(float(value) for value in residuals),
            mass_residual=float(update_budget - fallback_weights.sum()),
        )

    mean_vector = gains_array.mean(axis=0)
    if fold_count > 1:
        centered = gains_array - mean_vector[None, :]
        covariance_of_mean = centered.T @ centered / (fold_count * (fold_count - 1))
        covariance_of_mean = (covariance_of_mean + covariance_of_mean.T) * 0.5
    else:
        covariance_of_mean = np.zeros((ray_count, ray_count), dtype=np.float64)

    from scipy.optimize import minimize

    def objective(weights: np.ndarray) -> float:
        variance = max(float(weights @ covariance_of_mean @ weights), 0.0)
        return float(-mean_vector @ weights + uncertainty_scale * math.sqrt(variance))

    def gradient(weights: np.ndarray) -> np.ndarray:
        covariance_weights = covariance_of_mean @ weights
        variance = max(float(weights @ covariance_weights), 0.0)
        if variance <= 1e-30:
            return -mean_vector.copy()
        return -mean_vector + uncertainty_scale * covariance_weights / math.sqrt(variance)

    def mass_constraint(weights: np.ndarray) -> float:
        return update_budget - float(np.sum(weights))

    def fold_constraints(weights: np.ndarray) -> np.ndarray:
        return margin - _constraint_residuals(gains_array, deltas, weights)

    constraints = [
        {
            "type": "ineq",
            "fun": mass_constraint,
            "jac": lambda weights: -np.ones_like(weights),
        },
        {
            "type": "ineq",
            "fun": fold_constraints,
            "jac": lambda weights: gains_array,
        },
    ]

    best_feasible_weights: np.ndarray | None = zero_weights.copy() if noop_feasible else lp_weights
    best_feasible_objective = objective(zero_weights) if noop_feasible else math.inf
    if lp_weights is not None and not noop_feasible:
        best_feasible_objective = objective(lp_weights)
    best_candidate = zero_weights.copy()
    best_violation = max(0.0, float((zero_residuals - margin).max()), float(-mass_constraint(zero_weights)))
    solver_success = False
    saw_solver_result = False

    starts = _deterministic_starts(ray_count, update_budget)
    if lp_weights is not None:
        starts.insert(1, lp_weights)
    for initial in starts:
        try:
            result = minimize(
                objective,
                initial,
                method="SLSQP",
                jac=gradient,
                bounds=[(0.0, update_budget)] * ray_count,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-10, "disp": False},
            )
        except Exception:
            continue
        saw_solver_result = True
        candidate = _project_simplex_with_noop(result.x if result.x is not None else initial, update_budget)
        if not np.isfinite(candidate).all():
            continue
        residuals = _constraint_residuals(gains_array, deltas, candidate)
        mass_residual = mass_constraint(candidate)
        violation = max(0.0, float((residuals - margin).max()), float(-mass_residual))
        if violation < best_violation:
            best_violation = violation
            best_candidate = candidate
        feasible = bool(
            violation <= feasibility_tolerance
            and (candidate >= -feasibility_tolerance).all()
            and float(candidate.sum()) <= update_budget + feasibility_tolerance
        )
        if feasible:
            value = objective(candidate)
            if value < best_feasible_objective:
                best_feasible_objective = value
                best_feasible_weights = candidate
            solver_success = solver_success or bool(result.success)

    if best_feasible_weights is None:
        weights = lp_weights if lp_weights is not None else best_candidate
        feasible = bool(lp_weights is not None)
        solver_status = "optimization_failed_feasible_lp_fallback" if feasible else "optimization_failed_no_feasible_candidate"
        solver_success = False
    else:
        weights = _project_simplex_with_noop(best_feasible_weights, update_budget)
        feasible = True
        if np.allclose(weights, 0.0, atol=feasibility_tolerance):
            if solver_success:
                solver_status = "noop_feasible"
            elif saw_solver_result:
                solver_status = "optimization_warning_noop_fallback"
            else:
                solver_status = "optimization_failed_noop_fallback"
        elif solver_success:
            solver_status = "optimal"
        elif saw_solver_result:
            solver_status = "optimization_warning_feasible_fallback"
            solver_success = False
        else:
            solver_status = "optimization_failed_feasible_lp_fallback"
            solver_success = False

    mean_gain, standard_error, segment_gains, score = _statistics(
        gains_array, weights, uncertainty_scale
    )
    residuals = _constraint_residuals(gains_array, deltas, weights)
    return SafeReachableConeSolution(
        feasible=feasible,
        solver_success=solver_success,
        solver_status=solver_status,
        score=score,
        mean_gain=mean_gain,
        standard_error=standard_error,
        weights=tuple(float(value) for value in weights),
        segment_gains=tuple(float(value) for value in segment_gains),
        segment_direction_gains=tuple(tuple(float(value) for value in row) for row in gains_array),
        constraint_residuals=tuple(float(value) for value in residuals),
        mass_residual=float(update_budget - weights.sum()),
    )


def safe_reachable_descent_cone_score(
    consumer_gradients: Sequence[GradientRow],
    reconstruction_gradients: Sequence[GradientRow],
    radii: Sequence[float],
    base_loss_deltas: Sequence[float],
    *,
    margin: float = 0.0,
    update_budget: float = 1.0,
    uncertainty_scale: float = 1.0,
    feasibility_tolerance: float = 1e-8,
) -> SafeReachableConeSolution:
    """Score safe reachable mixtures directly from task and reconstruction gradients."""

    deltas = _validate_gradients(
        consumer_gradients,
        reconstruction_gradients,
        radii,
        base_loss_deltas,
        update_budget,
        uncertainty_scale,
    )
    if not math.isfinite(margin):
        raise ValueError("margin must be finite")
    gains = _direction_statistics(consumer_gradients, reconstruction_gradients, radii)
    return solve_safe_reachable_cone(
        gains,
        deltas,
        margin=margin,
        update_budget=update_budget,
        uncertainty_scale=uncertainty_scale,
        feasibility_tolerance=feasibility_tolerance,
    )
