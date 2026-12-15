from __future__ import annotations

import json
import sys

import pytest

from research_propagation.select_budgeted_coverage_router import select


def _module() -> dict:
    return {
        "sampled_blocked_events": 1,
        "sampled_potential_events": 10,
        "sampled_reachable_events": 10,
        "sampled_positive_reachable_events": 5,
        "sampled_negative_reachable_events": 5,
    }


def _row(
    block: int,
    lcb: float,
    signature: list[float] | None = None,
    *,
    positive_event: float | None = None,
    absolute_event: float | None = None,
) -> dict:
    row = {
        "block": block,
        "score": lcb,
        "standard_error": 0.01,
        "lower_confidence_bound": lcb,
        "modules": [_module()],
    }
    if signature is not None:
        row["event_signature"] = signature
    if positive_event is not None:
        row["positive_event_estimate"] = positive_event
    if absolute_event is not None:
        row["absolute_event_estimate"] = absolute_event
    return row


def _probe() -> dict:
    return {
        "method": "clean-dcep",
        "source": "source",
        "anchor": "anchor",
        "input_audit": {"selection_split": "train", "heldout_or_test_read": False},
        "audit": {
            "heldout_or_test_read": False,
            "heldout_reads": 0,
            "candidate_checkpoints_written": 0,
        },
        "cost": {"heldout_reads": 0, "candidate_checkpoints_written": 0},
        "controls": {
            "signed_linear": [5, 4, 3],
            "local_error": [0, 1, 2],
            "riub_proxy": [2, 5, 0],
        },
        "block_linear_displacement_gain": [0.1, -0.2, 3.0, 0.4, 0.5, 0.6],
        "residual_norm": [1.0, 1.0, 2.0, 1.0, 1.0, 1.0],
        "cotangent_norm": [1.0, 1.0, 2.0, 1.0, 1.0, 1.0],
        "scores": [
            _row(0, 0.8, [1.0, 0.0], positive_event=0.1, absolute_event=0.2),
            _row(1, 0.7, [0.9, 0.1], positive_event=0.2, absolute_event=0.3),
            _row(2, 0.6, [0.0, 1.0], positive_event=0.9, absolute_event=1.0),
            _row(3, 0.5, [0.0, 0.9], positive_event=0.3, absolute_event=0.4),
            _row(4, 0.4, [0.5, 0.5], positive_event=0.4, absolute_event=0.5),
            _row(5, 0.3, [0.2, 0.8], positive_event=0.5, absolute_event=0.6),
        ],
    }


def test_budgeted_coverage_returns_fixed_budget_and_multiple_views() -> None:
    result = select(_probe(), budget=3, depth_strata=3)

    assert len(result["selected_blocks"]) == 3
    assert len(set(result["selected_blocks"])) == 3
    assert result["heldout_or_test_read"] is False
    assert result["formula"].startswith("greedy marginal")
    assert result["severity_view"]["available"] is True
    assert result["directional_event_views"]["positive_event"]["available"] is True
    assert result["directional_event_views"]["absolute_event"]["available"] is True
    assert result["directional_event_views"]["signed_abs"]["available"] is True
    assert "top1" in result["rank_bucket_weights"]
    assert {row["depth_bin"] for row in result["trace"]} >= {0, 1}
    assert all("rank_buckets" in row and "new_rank_buckets" in row for row in result["trace"])
    assert any(row["view_scores"]["signed"] > 0 for row in result["trace"])
    assert any(row["view_scores"]["local"] > 0 for row in result["trace"])
    assert any(row["view_scores"]["severity"] > 0 for row in result["trace"])
    assert any(row["view_scores"]["positive_event"] > 0 for row in result["trace"])
    assert any(row["view_scores"]["absolute_event"] > 0 for row in result["trace"])
    assert any(row["view_scores"]["signed_abs"] > 0 for row in result["trace"])


def test_budgeted_coverage_is_repeatable() -> None:
    first = select(_probe(), budget=3, depth_strata=3)
    second = select(_probe(), budget=3, depth_strata=3)

    assert first["selected_blocks"] == second["selected_blocks"]
    assert first["trace"] == second["trace"]


def test_budgeted_coverage_explicit_rank_buckets_cover_mid_rank_controls() -> None:
    probe = {
        "input_audit": {"selection_split": "train", "heldout_or_test_read": False},
        "audit": {
            "heldout_or_test_read": False,
            "heldout_reads": 0,
            "candidate_checkpoints_written": 0,
        },
        "cost": {"heldout_reads": 0, "candidate_checkpoints_written": 0},
        "controls": {"signed_linear": list(range(12)), "local_error": [], "riub_proxy": []},
        "scores": [_row(block, 12.0 - block) for block in range(12)],
    }

    result = select(
        probe,
        budget=4,
        disagreement_weight=0.0,
        view_coverage_weight=1.0,
        facility_weight=0.0,
        depth_weight=0.0,
    )

    assert result["selected_blocks"] == [0, 1, 3, 6]
    signed_buckets = [row["rank_buckets"]["signed"] for row in result["trace"]]
    assert signed_buckets == ["top1", "top3", "top6", "top10"]
    assert "signed:top6" in result["trace"][2]["new_rank_buckets"]
    assert "signed:top10" in result["trace"][3]["new_rank_buckets"]


def test_budgeted_coverage_missing_severity_arrays_falls_back_to_zero_view() -> None:
    probe = _probe()
    del probe["block_linear_displacement_gain"]
    del probe["residual_norm"]
    del probe["cotangent_norm"]

    result = select(probe, budget=2)

    assert result["severity_view"]["available"] is False
    assert "zero view" in result["severity_view"]["fallback"]
    assert all(row["view_scores"]["severity"] == 0.0 for row in result["trace"])
    assert result["directional_event_views"]["signed_abs"]["available"] is False
    assert all(row["view_scores"]["signed_abs"] == 0.0 for row in result["trace"])


def test_budgeted_coverage_missing_directional_event_fields_falls_back() -> None:
    probe = _probe()
    for row in probe["scores"]:
        row.pop("positive_event_estimate")
        row.pop("absolute_event_estimate")

    result = select(probe, budget=2)

    assert result["directional_event_views"]["positive_event"]["available"] is False
    assert result["directional_event_views"]["absolute_event"]["available"] is False
    assert all(row["view_scores"]["positive_event"] == 0.0 for row in result["trace"])
    assert all(row["view_scores"]["absolute_event"] == 0.0 for row in result["trace"])


def test_budgeted_coverage_rejects_metric_leakage() -> None:
    probe = _probe()
    probe["ppl_result"] = {"wikitext": 10.0}

    with pytest.raises(ValueError, match="forbidden post-selection metric field"):
        select(probe, budget=2)


def test_budgeted_coverage_still_rejects_quality_fields_with_severity_present() -> None:
    probe = _probe()
    probe["accuracy"] = 0.99

    with pytest.raises(ValueError, match="forbidden post-selection metric field"):
        select(probe, budget=2)


def test_budgeted_coverage_requires_clean_train_only_audit() -> None:
    probe = _probe()
    probe["audit"]["heldout_reads"] = 1

    with pytest.raises(ValueError, match="heldout reads"):
        select(probe, budget=2)


def test_budgeted_coverage_cli_writes_provenance(tmp_path) -> None:
    from research_propagation.select_budgeted_coverage_router import main

    probe_path = tmp_path / "probe.json"
    output_path = tmp_path / "coverage.json"
    probe_path.write_text(json.dumps(_probe()), encoding="utf-8")
    old_argv = sys.argv
    sys.argv = [
        "select_budgeted_coverage_router.py",
        "--probe",
        str(probe_path),
        "--output",
        str(output_path),
        "--budget",
        "2",
    ]
    try:
        main()
    finally:
        sys.argv = old_argv

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["source_probe_sha256"]
    assert len(result["selected_blocks"]) == 2
