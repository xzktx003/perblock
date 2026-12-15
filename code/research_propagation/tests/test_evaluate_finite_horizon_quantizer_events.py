from research_propagation.evaluate_finite_horizon_quantizer_events import (
    audit,
    historical_parent_seconds,
)


def _probe(scores, selected=(0, 1)):
    return {
        "method": "FHQE-stable-first-passage-v1",
        "configuration": {"selected_count": 2},
        "selected_blocks": list(selected),
        "selection": {"riub_fallback_count": 0},
        "elapsed_seconds": 1.0,
        "audit": {
            "optimizer_updates_executed": 0,
            "model_checkpoint_written": False,
        },
        "summary": [
            {
                "block": index,
                "acquisition_score": score,
                "repair_upper_bound_mean": riub,
                "reconstruction_norm_mean": local,
            }
            for index, (score, riub, local) in enumerate(scores)
        ],
        "validation_or_test_input": None,
    }


def _oracle(gains):
    return {"blocks": [{"block": i, "oracle_gain": gain} for i, gain in enumerate(gains)]}


def test_historical_parent_seconds_rejects_missing_rows():
    try:
        historical_parent_seconds({})
    except ValueError as error:
        assert "block wall-time" in str(error)
    else:
        raise AssertionError("missing rows should fail")


def test_audit_passes_only_when_component_beats_controls_and_cost():
    probe = _probe(
        [
            (4.0, 1.0, 1.0),
            (3.0, 2.0, 2.0),
            (2.0, 4.0, 4.0),
            (1.0, 3.0, 3.0),
        ]
    )
    result = audit(
        probe,
        _oracle([0.5, 0.4, -0.2, -0.1]),
        {
            "candidate_generation_cost": {
                "block_wall_seconds": [
                    {"elapsed_seconds": 2.0},
                    {"elapsed_seconds": 2.0},
                ]
            }
        },
        {"cost": {"probe_seconds": 10.0, "candidate_generation_seconds": 10.0}},
        budget=2,
    )
    assert result["innovation_gate_passed"]
    assert result["gates"]["beats_local_error6_utility"]
    assert result["cost"]["projected_probe_plus_parent_seconds"] == 5.0


def test_audit_does_not_hide_fallback_or_bad_utility():
    probe = _probe(
        [
            (4.0, 1.0, 1.0),
            (3.0, 2.0, 2.0),
            (2.0, 4.0, 4.0),
            (1.0, 3.0, 3.0),
        ]
    )
    probe["selection"]["riub_fallback_count"] = 1
    result = audit(
        probe,
        _oracle([-0.5, -0.4, 0.2, 0.1]),
        {
            "candidate_generation_cost": {
                "block_wall_seconds": [{"elapsed_seconds": 2.0}]
            }
        },
        {"cost": {"probe_seconds": 10.0, "candidate_generation_seconds": 10.0}},
        budget=2,
    )
    assert not result["innovation_gate_passed"]
    assert not result["gates"]["no_riub_fallback"]
    assert not result["gates"]["positive_selected_utility"]


def test_development_oracle_can_pass_component_but_not_innovation_gate():
    probe = _probe(
        [
            (4.0, 1.0, 1.0),
            (3.0, 2.0, 2.0),
            (2.0, 4.0, 4.0),
            (1.0, 3.0, 3.0),
        ]
    )
    probe["method"] = "AFEC-anchor-referenced-event-continuation-v2"
    result = audit(
        probe,
        _oracle([0.5, 0.4, -0.2, -0.1]),
        {
            "candidate_generation_cost": {
                "block_wall_seconds": [{"elapsed_seconds": 2.0}]
            }
        },
        {"cost": {"probe_seconds": 10.0, "candidate_generation_seconds": 10.0}},
        budget=2,
        evaluation_role="development",
    )
    assert result["component_gate_passed"]
    assert not result["innovation_gate_passed"]
