from __future__ import annotations

import pytest

from research_propagation.select_pear_cirs_prefilter import select


def _probe() -> dict:
    rows = []
    for block, gain in enumerate([8.0, 6.0, 5.0, 4.0, 3.0, 2.0]):
        rows.append(
            {
                "block": block,
                "score": gain,
                "event_gain_upper_bound": 10.0 if block % 2 == 0 else 7.0,
                "blocked_events": block,
                "potential_events": 100.0,
            }
        )
    return {
        "scores": rows,
        "input_audit": {"heldout_or_test_read": False},
        "audit": {"heldout_or_test_read": False, "candidate_checkpoint_written": False},
        "cost": {"heldout_reads": 0, "candidate_checkpoint_written": 0, "candidate_checkpoints_written": 0},
    }


def test_pear_fuses_directional_efficiency_and_safety() -> None:
    result = select(_probe(), shortlist_size=3)
    assert result["selected_blocks"] == [0, 1, 2]
    assert result["rank_views"] == ["signed_event_gain", "directional_efficiency", "event_safety"]
    assert result["quality_metrics_read"] is False
    assert result["proxy_is_not_deployment_decision"] is True


def test_pear_rejects_posthoc_provenance() -> None:
    probe = _probe()
    probe["historical_positive_recall_posthoc"] = {"accepted": [1]}
    with pytest.raises(ValueError, match="forbidden post-selection"):
        select(probe, shortlist_size=2)


def test_pear_rejects_invalid_event_bounds() -> None:
    probe = _probe()
    probe["scores"][0]["blocked_events"] = 101
    with pytest.raises(ValueError, match="invalid event counts"):
        select(probe, shortlist_size=2)


def test_pear_accepts_confidence_interval_and_module_event_schema() -> None:
    probe = _probe()
    for row in probe["scores"]:
        row.pop("event_gain_upper_bound")
        row["standard_error"] = 0.1
        row.pop("blocked_events")
        row.pop("potential_events")
        row["modules"] = [
            {"sampled_blocked_events": 1, "sampled_potential_events": 10},
        ]
    result = select(probe, shortlist_size=2)
    assert len(result["selected_blocks"]) == 2
