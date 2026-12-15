"""Construction-only fixed-schedule calibration for curvature-damped CIRO."""

from __future__ import annotations

import math
from typing import Any, Sequence

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair


PROTOCOL = "ciro_curvature_global_twofold_calibration_v1"
GAMMA = 1.05
FLOOR_FRACTION = 0.05
NLL_TOLERANCE = 1e-4
MAJORIZATION_TOLERANCE = 1e-4
DENOMINATOR_EPSILON = 1e-12
MAX_BETA_UPDATES = 3
MANDATORY_MIN_UPDATES = 1


def _two_finite(values: Sequence[float], *, label: str) -> tuple[float, float]:
    if len(values) != 2:
        raise ValueError(f"{label} must contain exactly two folds")
    parsed = (float(values[0]), float(values[1]))
    if any(not math.isfinite(value) for value in parsed):
        raise ValueError(f"{label} must be finite")
    return parsed


def _validate_selection(
    selected: Sequence[CurvatureRootPair],
    *,
    budget: int,
    current_betas: tuple[float, float],
) -> None:
    if len(selected) != budget or len({root.id for root in selected}) != budget:
        raise ValueError("calibration selection must contain exact budget unique physical roots")
    row_keys = {(root.module, root.row) for root in selected}
    if len(row_keys) != budget:
        raise ValueError("calibration selection must contain at most one root per module row")
    for root in selected:
        if len(root.fold_quadratic_energy) != 2:
            raise ValueError("root must retain two-fold raw quadratic energy")
        for fold in range(2):
            quadratic = float(root.fold_quadratic_energy[fold])
            penalty = float(root.fold_penalty[fold])
            if not math.isfinite(quadratic) or quadratic < 0.0:
                raise ValueError("root quadratic energy must be finite nonnegative")
            if not math.isclose(
                penalty,
                current_betas[fold] * quadratic,
                rel_tol=2e-6,
                abs_tol=1e-9,
            ):
                raise ValueError("root penalty is inconsistent with current beta and quadratic energy")


def calibration_iteration(
    *,
    selected: Sequence[CurvatureRootPair],
    budget: int,
    current_betas: Sequence[float],
    anchor_nll: Sequence[float],
    replay_nll: Sequence[float],
    completed_updates: int,
) -> dict[str, Any]:
    """Evaluate one replay and deterministically propose the next global betas.

    The update uses only construction-fold quantities.  It is an empirical
    aggregate majorizer calibration, not a Hessian or held-out NLL certificate.
    """

    if int(budget) != budget or int(budget) <= 0:
        raise ValueError("budget must be a positive integer")
    if int(completed_updates) != completed_updates or not 0 <= int(completed_updates) <= MAX_BETA_UPDATES:
        raise ValueError("completed_updates is outside the frozen schedule")
    betas = _two_finite(current_betas, label="current_betas")
    if any(beta < 0.0 for beta in betas):
        raise ValueError("current_betas must be nonnegative")
    anchor = _two_finite(anchor_nll, label="anchor_nll")
    replay = _two_finite(replay_nll, label="replay_nll")
    _validate_selection(selected, budget=int(budget), current_betas=betas)

    linear_sums = tuple(float(sum(root.fold_linear[fold] for root in selected)) for fold in range(2))
    quadratic_sums = tuple(float(sum(root.fold_quadratic_energy[fold] for root in selected)) for fold in range(2))
    penalty_sums = tuple(float(sum(root.fold_penalty[fold] for root in selected)) for fold in range(2))
    majorized_sums = tuple(float(sum(root.fold_majorized[fold] for root in selected)) for fold in range(2))
    actual_deltas = tuple(replay[fold] - anchor[fold] for fold in range(2))

    proposed = []
    updates = []
    for fold in range(2):
        denominator = quadratic_sums[fold]
        residual = actual_deltas[fold] - linear_sums[fold]
        if denominator <= DENOMINATOR_EPSILON:
            if residual > MAJORIZATION_TOLERANCE:
                raise ValueError("positive unexplained residual with zero quadratic calibration denominator")
            empirical_beta = 0.0
            floor_beta = 0.0
        else:
            empirical_beta = max(0.0, residual) / denominator
            floor_beta = FLOOR_FRACTION * abs(linear_sums[fold]) / denominator
        next_beta = max(betas[fold], GAMMA * empirical_beta, floor_beta)
        proposed.append(float(next_beta))
        updates.append(
            {
                "fold": fold,
                "actual_delta_nll": actual_deltas[fold],
                "linear_sum": linear_sums[fold],
                "quadratic_energy_sum": denominator,
                "penalty_sum": penalty_sums[fold],
                "majorized_sum": majorized_sums[fold],
                "unexplained_residual": residual,
                "empirical_beta": empirical_beta,
                "floor_beta": floor_beta,
                "proposed_beta": next_beta,
            }
        )

    construction_nonworse = all(delta <= NLL_TOLERANCE for delta in actual_deltas)
    empirically_majorized = all(
        actual_deltas[fold] <= majorized_sums[fold] + MAJORIZATION_TOLERANCE for fold in range(2)
    )
    method_active = any(beta > 0.0 for beta in betas)
    mandatory_update_done = int(completed_updates) >= MANDATORY_MIN_UPDATES
    accepted = construction_nonworse and empirically_majorized and method_active and mandatory_update_done
    can_update = (not accepted) and int(completed_updates) < MAX_BETA_UPDATES
    exhausted = (not accepted) and not can_update
    return {
        "protocol": PROTOCOL,
        "budget": int(budget),
        "completed_updates": int(completed_updates),
        "current_betas": list(betas),
        "proposed_betas": proposed,
        "folds": updates,
        "checks": {
            "construction_nonworse": construction_nonworse,
            "empirically_majorized": empirically_majorized,
            "method_active": method_active,
            "mandatory_update_done": mandatory_update_done,
        },
        "accepted": accepted,
        "can_update": can_update,
        "exhausted": exhausted,
        "fixed_schedule": {
            "gamma": GAMMA,
            "floor_fraction": FLOOR_FRACTION,
            "nll_tolerance": NLL_TOLERANCE,
            "majorization_tolerance": MAJORIZATION_TOLERANCE,
            "denominator_epsilon": DENOMINATOR_EPSILON,
            "max_beta_updates": MAX_BETA_UPDATES,
            "mandatory_min_updates": MANDATORY_MIN_UPDATES,
        },
        "construction_only": True,
        "transformer_nll_certificate": False,
    }
