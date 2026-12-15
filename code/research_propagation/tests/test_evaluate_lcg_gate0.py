from research_propagation.evaluate_lcg_gate0 import evaluate


def test_gate0_uses_frozen_budget_matched_controls_and_full_probe_cost():
    probe = {
        "source": "local/qwen-test",
        "method": "RAUBA-LOQ-reachable-sign-cone-one-SE-v1",
        "validation_or_test_input": None,
        "selected_blocks": [4, 5],
        "summary": [
            {
                "block": block,
                "lcg_acquisition_score": lcg,
                "lcg_mean_gain": lcg,
                "lcg_standard_error": 0.0,
                "lcg_selected_direction_weights": [1.0],
                "lcg_segment_gains": [lcg],
                "repair_upper_bound_mean": riub,
                "local_error_mse": local,
                "v37_acquisition_score": v37,
                "lcg_solver_success": True,
            }
            for block, lcg, riub, local, v37 in [
                (0, 0.0, 6.0, 1.0, 1.0),
                (1, 0.0, 5.0, 2.0, 2.0),
                (2, 0.0, 4.0, 5.0, 4.0),
                (3, 0.0, 3.0, 6.0, 6.0),
                (4, 10.0, 2.0, 4.0, 5.0),
                (5, 9.0, 1.0, 3.0, 3.0),
            ]
        ],
        "audit": {
            "optimizer_updates_executed": 0,
            "ephemeral_quantizer_updates_executed": 0,
            "model_checkpoint_written": False,
        },
        "cost": {"elapsed_seconds": 10.0},
    }
    oracle = {
        "blocks": [
            {"block": 0, "oracle_gain": -1.0},
            {"block": 1, "oracle_gain": 0.0},
            {"block": 2, "oracle_gain": 1.0},
            {"block": 3, "oracle_gain": 8.0},
            {"block": 4, "oracle_gain": 10.0},
            {"block": 5, "oracle_gain": 9.0},
        ]
    }
    result = evaluate(
        probe,
        oracle,
        budget=2,
        historical_accepted=[4],
        baseline_probe_seconds=100.0,
        baseline_generation_seconds=300.0,
        baseline_budget=11,
    )
    assert result["gate0_passed"]
    assert result["selected_blocks"] == [4, 5]
    assert result["cost_projection"]["total_cost_reduction_projected"] > 0.20


def test_gate0_fails_when_the_new_score_does_not_beat_local_error():
    probe = {
        "source": "local/qwen-test",
        "method": "RAUBA-LOQ-reachable-sign-cone-one-SE-v1",
        "validation_or_test_input": None,
        "selected_blocks": [4, 5],
        "summary": [
            {
                "block": block,
                "lcg_acquisition_score": lcg,
                "lcg_mean_gain": lcg,
                "lcg_standard_error": 0.0,
                "lcg_selected_direction_weights": [1.0],
                "lcg_segment_gains": [lcg],
                "repair_upper_bound_mean": riub,
                "local_error_mse": local,
                "v37_acquisition_score": v37,
                "lcg_solver_success": True,
            }
            for block, lcg, riub, local, v37 in [
                (0, 0.0, 6.0, 1.0, 1.0),
                (1, 0.0, 5.0, 2.0, 2.0),
                (2, 0.0, 4.0, 5.0, 4.0),
                (3, 0.0, 3.0, 6.0, 6.0),
                (4, 10.0, 2.0, 4.0, 5.0),
                (5, 9.0, 1.0, 3.0, 3.0),
            ]
        ],
        "audit": {
            "optimizer_updates_executed": 0,
            "ephemeral_quantizer_updates_executed": 0,
            "model_checkpoint_written": False,
        },
        "cost": {"elapsed_seconds": 10.0},
    }
    oracle = {
        "blocks": [
            {"block": 0, "oracle_gain": 20.0},
            {"block": 1, "oracle_gain": 19.0},
            {"block": 2, "oracle_gain": 10.0},
            {"block": 3, "oracle_gain": 8.0},
            {"block": 4, "oracle_gain": 1.0},
            {"block": 5, "oracle_gain": 0.0},
        ]
    }
    result = evaluate(
        probe,
        oracle,
        budget=2,
        historical_accepted=[4],
        baseline_probe_seconds=100.0,
        baseline_generation_seconds=300.0,
        baseline_budget=11,
    )
    assert not result["checks"]["lcg_utility_strictly_exceeds_riub_and_local_error_and_v37"]
    assert not result["gate0_passed"]
