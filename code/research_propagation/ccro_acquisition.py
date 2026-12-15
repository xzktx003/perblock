"""CIRS-constrained feasibility over observed quantizer update rays."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ReachableObjectiveCertificate:
    """Feasibility of linearized objectives in a convex update-ray hull."""

    feasible: bool
    solver_success: bool
    minimum_update_mass: float | None
    direction_weights: tuple[float, ...]
    predicted_constraint_changes: tuple[float, ...]
    maximum_constraint_change: float | None


def reachable_objective_certificate(
    base_changes: Sequence[float],
    objective_gains: Sequence[Sequence[float]],
    *,
    update_mass_budget: float = 1.0,
    allowed_changes: Sequence[float] | None = None,
) -> ReachableObjectiveCertificate:
    """Find the smallest convex update mass satisfying every objective.

    ``base_changes[a]`` is objective ``a``'s candidate-initialization change
    relative to the anchor. ``objective_gains[a][j]`` is the predicted decrease
    delivered by reconstruction ray ``j``. The certificate solves

    ``base_changes - objective_gains @ weights <= allowed_changes``

    with nonnegative weights whose sum is at most ``update_mass_budget``.
    """

    base = np.asarray(base_changes, dtype=np.float64)
    gains = np.asarray(objective_gains, dtype=np.float64)
    if base.ndim != 1 or base.size == 0:
        raise ValueError("base changes must be a non-empty vector")
    if gains.ndim != 2 or gains.shape[0] != base.size or gains.shape[1] == 0:
        raise ValueError("objective gains must be constraints-by-rays")
    if not np.isfinite(base).all() or not np.isfinite(gains).all():
        raise ValueError("certificate inputs must be finite")
    if not math.isfinite(update_mass_budget) or not 0.0 < update_mass_budget <= 1.0:
        raise ValueError("update mass budget must be in (0, 1]")

    if allowed_changes is None:
        allowed = np.zeros_like(base)
    else:
        allowed = np.asarray(allowed_changes, dtype=np.float64)
        if allowed.shape != base.shape or not np.isfinite(allowed).all():
            raise ValueError("allowed changes must be finite and match the constraints")

    from scipy.optimize import linprog

    ray_count = gains.shape[1]
    result = linprog(
        np.ones(ray_count, dtype=np.float64),
        A_ub=np.vstack((-gains, np.ones((1, ray_count), dtype=np.float64))),
        b_ub=np.concatenate((allowed - base, [float(update_mass_budget)])),
        bounds=[(0.0, None)] * ray_count,
        method="highs",
    )
    if result.status == 2:
        return ReachableObjectiveCertificate(
            feasible=False,
            solver_success=True,
            minimum_update_mass=None,
            direction_weights=(),
            predicted_constraint_changes=(),
            maximum_constraint_change=None,
        )
    if not result.success or result.x is None or not np.isfinite(result.x).all():
        return ReachableObjectiveCertificate(
            feasible=False,
            solver_success=False,
            minimum_update_mass=None,
            direction_weights=(),
            predicted_constraint_changes=(),
            maximum_constraint_change=None,
        )

    weights = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0)
    changes = base - gains @ weights
    tolerance = 1e-8 * max(
        float(np.max(np.abs(base))),
        float(np.max(np.abs(allowed))),
        1.0,
    )
    feasible = bool(
        float(weights.sum()) <= update_mass_budget + tolerance
        and np.all(changes <= allowed + tolerance)
    )
    return ReachableObjectiveCertificate(
        feasible=feasible,
        solver_success=True,
        minimum_update_mass=float(weights.sum()) if feasible else None,
        direction_weights=tuple(float(value) for value in weights) if feasible else (),
        predicted_constraint_changes=(
            tuple(float(value) for value in changes) if feasible else ()
        ),
        maximum_constraint_change=float(np.max(changes - allowed)) if feasible else None,
    )
