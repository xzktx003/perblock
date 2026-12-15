from __future__ import annotations

import json

import pytest

from research_propagation.select_dcep_decision_guard import select


def _module(
    *,
    lcb: float,
    blocked: int = 0,
    potential: int = 100,
    positive: int = 50,
    negative: int = 50,
) -> dict:
    return {
        "module": "model.layers.0.mlp.down_proj",
        "lower_confidence_bound": lcb,
        "sampled_blocked_events": blocked,
        "sampled_potential_events": potential,
        "sampled_reachable_events": positive + negative,
        "sampled_positive_reachable_events": positive,
        "sampled_negative_reachable_events": negative,
    }


def _row(block: int, *, lcb: float, se: float, score: float, modules: list[dict]) -> dict:
    return {
        "block": block,
        "score": score,
        "standard_error": se,
        "lower_confidence_bound": lcb,
        "modules": modules,
    }


def _probe(rows: list[dict]) -> dict:
    return {
        "method": "unit-dcep",
        "source": "source",
        "anchor": "anchor",
        "input_audit": {"selection_split": "train", "heldout_or_test_read": False},
        "audit": {
            "heldout_or_test_read": False,
            "heldout_reads": 0,
            "candidate_checkpoints_written": 0,
        },
        "cost": {"heldout_reads": 0, "candidate_checkpoints_written": 0},
        "scores": rows,
    }


def test_decision_guard_penalizes_risky_high_lcb_block() -> None:
    safe = _row(
        0,
        lcb=0.99,
        se=0.01,
        score=0.99,
        modules=[_module(lcb=0.4), _module(lcb=0.5)],
    )
    risky = _row(
        1,
        lcb=1.0,
        se=10.0,
        score=0.01,
        modules=[
            _module(lcb=-0.8, blocked=80, potential=100, positive=95, negative=5),
            _module(lcb=-0.7, blocked=80, potential=100, positive=95, negative=5),
        ],
    )

    low = _row(2, lcb=0.0, se=0.01, score=0.01, modules=[_module(lcb=0.0)])

    result = select(_probe([risky, safe, low]), k=1)

    assert result["dcep_lcb_topk"] == [1]
    assert result["selected_blocks"] == [0]
    assert result["heldout_or_test_read"] is False
    assert result["formula"].startswith("guarded_score = minmax(LCB)")


def test_decision_guard_rejects_heldout_or_test_probe() -> None:
    probe = _probe([_row(0, lcb=1.0, se=0.1, score=1.0, modules=[_module(lcb=1.0)])])
    probe["input_audit"]["heldout_or_test_read"] = True

    with pytest.raises(ValueError, match="heldout_or_test_read=false"):
        select(probe, k=1)


def test_decision_guard_rejects_historical_metrics_even_if_not_in_scores() -> None:
    probe = _probe([_row(0, lcb=1.0, se=0.1, score=1.0, modules=[_module(lcb=1.0)])])
    probe["historical_positive_recall_posthoc"] = {"selected": [0]}

    with pytest.raises(ValueError, match="forbidden post-selection metric field"):
        select(probe, k=1)


def test_decision_guard_cli_writes_provenance(tmp_path) -> None:
    from research_propagation.select_dcep_decision_guard import main

    probe_path = tmp_path / "probe.json"
    output_path = tmp_path / "guard.json"
    probe_path.write_text(
        json.dumps(
            _probe(
                [
                    _row(0, lcb=1.0, se=0.1, score=1.0, modules=[_module(lcb=1.0)]),
                    _row(1, lcb=0.5, se=0.1, score=0.5, modules=[_module(lcb=0.5)]),
                ]
            )
        ),
        encoding="utf-8",
    )
    import sys

    old_argv = sys.argv
    sys.argv = [
        "select_dcep_decision_guard.py",
        "--probe",
        str(probe_path),
        "--output",
        str(output_path),
        "--k",
        "1",
    ]
    try:
        main()
    finally:
        sys.argv = old_argv
    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["source_probe_sha256"]
    assert result["selected_blocks"] == [0]
