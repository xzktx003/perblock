from __future__ import annotations

from research_propagation.evaluate_safe_reachable_cone_gate0 import evaluate


def _probe() -> dict:
    rows = []
    for block in range(5):
        rows.append(
            {
                "block": block,
                "safe_cone_feasible": True,
                "safe_cone_solver_success": True,
                "safe_cone_score": [1.0, 2.0, 5.0, 3.0, 4.0][block],
                "safe_cone_mean_gain": [2.0, 3.0, 6.0, 4.0, 5.0][block],
                "safe_cone_standard_error": 1.0,
                "safe_cone_weights": [0.5, 0.25],
                "safe_cone_segment_gains": [1.0, 2.0],
                "safe_cone_segment_direction_gains": [[2.0, 0.0], [0.0, 2.0]],
                "safe_cone_base_task_deltas": [0.5, 0.5],
                "safe_cone_constraint_residuals": [-0.5, -0.5],
                "repair_upper_bound_mean": 10.0 - block,
                "local_error_mse": 5.0 - block,
                "lcg_acquisition_score": float(block),
                "v37_acquisition_score": float(4 - block),
            }
        )
    return {
        "source": "model",
        "method": "safe-cone-test",
        "validation_or_test_input": None,
        "configuration": {"selected_count": 1},
        "selected_blocks": [2],
        "summary": rows,
        "audit": {
            "optimizer_updates_executed": 0,
            "ephemeral_quantizer_updates_executed": 0,
            "model_checkpoint_written": False,
        },
        "cost": {"elapsed_seconds": 10.0},
    }


def test_gate0_uses_frozen_safe_rank_and_reports_cost() -> None:
    result = evaluate(_probe(), maximum_budget=1)
    assert result["selected_blocks"] == [2]
    assert result["gate0_passed"]
    assert result["cost_projection"]["safe_cone_total_seconds_projected"] > 10.0


def test_gate0_rejects_violated_fold_constraint() -> None:
    probe = _probe()
    probe["summary"][2]["safe_cone_constraint_residuals"] = [0.1, -0.5]
    result = evaluate(probe, maximum_budget=1)
    assert not result["checks"]["all_feasible_linearized_constraints_hold"]
    assert not result["gate0_passed"]


def test_gate0_compares_control_sets_not_rank_order() -> None:
    probe = _probe()
    probe["summary"][2]["lcg_acquisition_score"] = 99.0
    result = evaluate(probe, maximum_budget=1)
    assert result["selected_blocks"] == [2]
    assert result["same_probe_controls"]["lcg"] == [2]
    assert not result["checks"]["selection_differs_from_each_same_probe_control"]
