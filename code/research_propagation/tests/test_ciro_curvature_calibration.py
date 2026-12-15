from __future__ import annotations

import pytest

from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.ciro_curvature_calibration import (
    FLOOR_FRACTION,
    GAMMA,
    MAX_BETA_UPDATES,
    calibration_iteration,
)


def root(
    row: int,
    *,
    beta: tuple[float, float],
    linear: tuple[float, float],
    quadratic: tuple[float, float],
) -> CurvatureRootPair:
    penalty = (beta[0] * quadratic[0], beta[1] * quadratic[1])
    majorized = (linear[0] + penalty[0], linear[1] + penalty[1])
    return CurvatureRootPair(
        id=f"m|r{row:05d}|g0000|recv000000|send000001",
        module="m",
        row=row,
        group=0,
        receiver_col=0,
        supplier_col=1,
        delta=1.0,
        fold_linear=linear,
        fold_quadratic_energy=quadratic,
        fold_penalty=penalty,
        fold_majorized=majorized,
        robust_cost=max(majorized),
        mean_cost=sum(majorized) / 2.0,
        stable_pair_id=f"m|r{row:05d}|g0000|d3ff0000000000000|recv000000|send000001",
    )


def test_first_beta_zero_iteration_retains_raw_denominator_and_mandates_update() -> None:
    selected = [root(0, beta=(0.0, 0.0), linear=(-0.20, -0.30), quadratic=(10.0, 20.0))]
    result = calibration_iteration(
        selected=selected,
        budget=1,
        current_betas=(0.0, 0.0),
        anchor_nll=(2.0, 3.0),
        replay_nll=(1.9, 2.6),
        completed_updates=0,
    )
    # Fold 0 residual is +0.10, so the empirical update dominates the 5% floor.
    assert result["folds"][0]["empirical_beta"] == pytest.approx(0.01)
    assert result["proposed_betas"][0] == pytest.approx(GAMMA * 0.01)
    # Fold 1 actual change beats its linear prediction, but the fixed 5% floor
    # still activates curvature rather than silently accepting beta=0.
    assert result["folds"][1]["empirical_beta"] == 0.0
    assert result["proposed_betas"][1] == pytest.approx(FLOOR_FRACTION * 0.30 / 20.0)
    assert result["accepted"] is False
    assert result["checks"]["mandatory_update_done"] is False
    assert result["can_update"] is True


def test_positive_beta_accepts_only_nonworse_empirically_majorized_replay() -> None:
    beta = (0.02, 0.03)
    selected = [root(0, beta=beta, linear=(-0.40, -0.50), quadratic=(10.0, 10.0))]
    result = calibration_iteration(
        selected=selected,
        budget=1,
        current_betas=beta,
        anchor_nll=(2.0, 2.0),
        replay_nll=(1.75, 1.75),
        completed_updates=1,
    )
    assert result["checks"] == {
        "construction_nonworse": True,
        "empirically_majorized": True,
        "method_active": True,
        "mandatory_update_done": True,
    }
    assert result["accepted"] is True
    assert result["can_update"] is False
    assert result["exhausted"] is False
    assert result["transformer_nll_certificate"] is False


def test_update_is_monotone_and_exhaustion_is_explicit() -> None:
    beta = (0.1, 0.1)
    selected = [root(0, beta=beta, linear=(-2.0, -2.0), quadratic=(1.0, 1.0))]
    result = calibration_iteration(
        selected=selected,
        budget=1,
        current_betas=beta,
        anchor_nll=(1.0, 1.0),
        replay_nll=(1.2, 1.3),
        completed_updates=MAX_BETA_UPDATES,
    )
    assert all(proposed >= current for proposed, current in zip(result["proposed_betas"], beta, strict=True))
    assert result["accepted"] is False
    assert result["can_update"] is False
    assert result["exhausted"] is True


def test_rejects_zero_denominator_unexplained_residual_and_bad_selection() -> None:
    zero = root(0, beta=(0.0, 0.0), linear=(-0.1, -0.1), quadratic=(0.0, 0.0))
    with pytest.raises(ValueError, match="zero quadratic"):
        calibration_iteration(
            selected=[zero],
            budget=1,
            current_betas=(0.0, 0.0),
            anchor_nll=(1.0, 1.0),
            replay_nll=(1.0, 1.0),
            completed_updates=0,
        )
    with pytest.raises(ValueError, match="exact budget unique"):
        calibration_iteration(
            selected=[zero, zero],
            budget=2,
            current_betas=(0.0, 0.0),
            anchor_nll=(1.0, 1.0),
            replay_nll=(0.8, 0.8),
            completed_updates=0,
        )


def test_rejects_penalty_not_matching_current_beta() -> None:
    inconsistent = root(0, beta=(0.1, 0.1), linear=(-1.0, -1.0), quadratic=(2.0, 2.0))
    with pytest.raises(ValueError, match="inconsistent"):
        calibration_iteration(
            selected=[inconsistent],
            budget=1,
            current_betas=(0.2, 0.2),
            anchor_nll=(1.0, 1.0),
            replay_nll=(0.9, 0.9),
            completed_updates=1,
        )
