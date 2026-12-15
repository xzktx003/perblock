from __future__ import annotations

import copy

import pytest

from research_propagation.evaluate_psrta_gate0 import evaluate


def _probe() -> dict:
    rows = []
    for block in range(36):
        rows.append(
            {
                "block": block,
                "single_ray_score": 100.0 - block,
                "single_ray_mean_gain": 100.0 - block,
                "single_ray_standard_error": 0.0,
                "single_ray_delta_l2_norm": 0.1,
                "single_ray_qdq_projected_modules": [{"alpha": 1.0, "candidate_ratio": 0.1, "projected_ratio": 0.1}],
                "repair_upper_bound_mean": 100.0 - block,
                "local_error_mse": float(block),
                "v37_acquisition_score": 200.0 - block,
            }
        )
    # Freeze a top-6 that covers the four known positives and differs from all controls.
    for block, score in zip((8, 29, 33, 34, 2, 3), (1000, 900, 800, 700, 600, 500)):
        rows[block]["single_ray_score"] = score
    for block, score in zip((8, 29, 33, 34, 4, 5), (1000, 900, 800, 700, 600, 500)):
        rows[block]["repair_upper_bound_mean"] = score
    for block, score in zip((8, 29, 33, 34, 6, 7), (-1000, -900, -800, -700, -600, -500)):
        rows[block]["local_error_mse"] = score
    for block, score in zip((8, 29, 33, 34, 10, 11), (1000, 900, 800, 700, 600, 500)):
        rows[block]["v37_acquisition_score"] = score
    return {
        "method": "RAUBA-projected-single-ray-task-acquisition-v1",
        "validation_or_test_input": None,
        "configuration": {
            "segments": 4,
            "seqlen": 2048,
            "selected_count": 6,
            "selection_method": "single_ray",
            "bits": 3,
            "group_size": 128,
            "reconstruction_dataset": "NeelNanda/pile-10k:train",
            "task_dataset": "wikitext-2-raw-v1:train",
            "single_ray_tangent_type": "projected_qdq_delta_after_direct_sign_mean_reconstruction_gradient_step",
        },
        "selected_blocks": [2, 3, 8, 29, 33, 34],
        "summary": rows,
        "audit": {
            "optimizer_updates_executed": 0,
            "transient_sign_step_and_qdq_projection_evaluations": 36,
            "updated_candidate_block_forwards": 0,
            "packed_candidate_weights_written": 0,
            "model_checkpoint_written": False,
            "training_segments_only": True,
            "validation_or_test_read": False,
        },
        "cost": {"elapsed_seconds": 80.0},
    }


def test_psrta_gate_passes_only_complete_recall_distinct_controls_and_cost():
    result = evaluate(_probe())
    assert result["gate0_passed"] is True
    assert result["positive_hits"] == [8, 29, 33, 34]
    assert result["positive_recall"] == 1.0
    assert all(result["checks"].values())


@pytest.mark.parametrize(
    ("mutation", "check"),
    [
        ("drop_positive", "top6_recalls_all_frozen_development_positives"),
        ("slow", "screen_within_100_seconds"),
        ("same_control", "selection_differs_from_each_same_probe_control"),
        ("zero_deployed_delta", "selected_blocks_have_nonzero_sampled_deployed_qdq_displacement"),
        ("bad_audit", "audit_matches_one_transient_step_per_layer_without_candidate_forward_or_export"),
    ],
)
def test_psrta_gate_reports_negative_scientific_outcomes(mutation, check):
    probe = copy.deepcopy(_probe())
    if mutation == "drop_positive":
        for block, score in zip((8, 29, 33, 4, 2, 3, 34), (1000, 900, 800, 700, 600, 500, 400)):
            probe["summary"][block]["single_ray_score"] = score
        probe["selected_blocks"] = [2, 3, 4, 8, 29, 33]
    elif mutation == "slow":
        probe["cost"]["elapsed_seconds"] = 100.01
    elif mutation == "same_control":
        for block, score in zip((2, 3, 8, 29, 33, 34), (6000, 5000, 4000, 3000, 2000, 1000)):
            probe["summary"][block]["repair_upper_bound_mean"] = score
    elif mutation == "zero_deployed_delta":
        for block in probe["selected_blocks"]:
            for module in probe["summary"][block]["single_ray_qdq_projected_modules"]:
                module["candidate_ratio"] = 0.0
                module["projected_ratio"] = 0.0
    else:
        probe["audit"]["updated_candidate_block_forwards"] = 1
    result = evaluate(probe)
    assert result["gate0_passed"] is False
    assert result["checks"][check] is False


def test_psrta_gate_rejects_protocol_mismatch():
    probe = _probe()
    probe["configuration"]["seqlen"] = 1024
    with pytest.raises(ValueError, match="configuration"):
        evaluate(probe)
