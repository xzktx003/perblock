from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_risk_budgeted_coverage_acquisition import (  # noqa: E402
    coverage_objective,
    marginal_coverage,
    select,
)


def _selector() -> dict:
    all_blocks = []
    fold_values = {
        0: [(2.0, 0.2, 0.1), (2.0, 0.1, 0.1)],
        1: [(1.5, 0.8, 0.2), (1.2, 0.7, 0.2)],
        2: [(-0.2, 2.0, 0.1), (-0.1, 1.8, 0.1)],
        3: [(0.4, 0.1, 2.0), (0.4, 0.1, 1.8)],
    }
    lcbs = {0: 1.5, 1: 1.0, 2: -0.5, 3: 0.0}
    for block, fold_rows in fold_values.items():
        folds = []
        for fold, (first_order, residual, curvature) in enumerate(fold_rows):
            folds.append(
                {
                    "fold": fold,
                    "first_order_gain": first_order,
                    "residual_alignment": residual,
                    "curvature_price": curvature,
                    "uncertainty": 0.0,
                }
            )
        all_blocks.append(
            {
                "block": block,
                "fold_count": 2,
                "score_lcb": lcbs[block],
                "score_mean": lcbs[block] + 0.1,
                "score_standard_error": 0.05,
                "folds": folds,
            }
        )
    return {
        "method": "rc2a-clean-selector",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "intervals": {
            "0": {"expected_candidate_cost_seconds": 4.0},
            "1": {"expected_candidate_cost_seconds": 1.0},
            "2": {"expected_candidate_cost_seconds": 1.0},
            "3": {"expected_candidate_cost_seconds": 1.0},
        },
        "all_blocks": all_blocks,
    }


def test_coverage_objective_is_monotone_and_has_diminishing_returns() -> None:
    cover = {
        0: {"a": 0.5, "b": 0.0},
        1: {"a": 0.5, "b": 0.5},
        2: {"a": 0.1, "b": 1.0},
    }
    weights = {"a": 1.0, "b": 2.0}

    assert coverage_objective([0], cover, weights) >= coverage_objective([], cover, weights)
    assert coverage_objective([0, 1], cover, weights) >= coverage_objective([0], cover, weights)
    gain_empty = marginal_coverage(1, [], cover, weights)
    gain_after = marginal_coverage(1, [0], cover, weights)
    assert gain_empty >= gain_after


def test_select_is_deterministic_and_records_train_only_provenance() -> None:
    first = select(_selector(), soft_budget=1, hard_budget=3)
    second = select(_selector(), soft_budget=1, hard_budget=3)

    assert first["ordered_acquisition_queue"] == second["ordered_acquisition_queue"]
    assert first["coverage_objective_trace"] == second["coverage_objective_trace"]
    assert first["selection_split"] == "train"
    assert first["heldout_or_test_read"] is False
    assert first["post_selection_metrics_read"] is False
    assert "source_payload_sha256" in first["provenance"]
    assert "proxy_mean" in first["intervals"][str(first["ordered_acquisition_queue"][0])]
    assert "proxy_ucb" in first["intervals"][str(first["ordered_acquisition_queue"][0])]
    assert "quality" not in json.dumps(first["coverage_objective_trace"]).lower()


def test_train_only_rejection_blocks_heldout_and_quality_inputs() -> None:
    heldout = _selector()
    heldout["heldout_or_test_read"] = True
    with pytest.raises(ValueError, match="heldout_or_test_read"):
        select(heldout, soft_budget=1, hard_budget=2)

    quality = _selector()
    quality["ppl_result"] = {"wiki": 10.0}
    with pytest.raises(ValueError, match="quality|metric"):
        select(quality, soft_budget=1, hard_budget=2)


def test_budget_and_duplicate_invariants() -> None:
    result = select(_selector(), soft_budget=1, hard_budget=3)
    queue = result["ordered_acquisition_queue"]
    assert len(queue) == 3
    assert len(set(queue)) == 3
    assert result["candidate_budget"] == 3
    assert len(result["coverage_objective_trace"]) == 3

    with pytest.raises(ValueError, match="soft_budget"):
        select(_selector(), soft_budget=3, hard_budget=2)
    with pytest.raises(ValueError, match="hard_budget"):
        select(_selector(), soft_budget=1, hard_budget=5)


def test_cost_aware_ordering_prefers_cheaper_comparable_candidate() -> None:
    result = select(
        _selector(),
        soft_budget=1,
        hard_budget=2,
        coverage_weight=0.0,
        benefit_weight=1.0,
        cost_penalty=1.0,
    )

    assert result["ordered_acquisition_queue"][0] == 1
    first_trace = result["coverage_objective_trace"][0]
    assert first_trace["positive_lcb_benefit"] == 1.0
    assert first_trace["expected_candidate_cost_seconds"] == 1.0


def test_negative_lcb_can_enter_only_as_coverage_reserve() -> None:
    result = select(
        _selector(),
        soft_budget=1,
        hard_budget=4,
        coverage_weight=1.0,
        benefit_weight=0.0,
    )

    reserve_rows = [
        row for row in result["coverage_objective_trace"] if row["raw_lcb"] <= 0.0
    ]
    assert reserve_rows
    assert all(row["selected_as"] == "coverage_reserve" for row in reserve_rows)


def test_cli_writes_no_quality_fields(tmp_path, monkeypatch) -> None:
    from research_propagation.select_risk_budgeted_coverage_acquisition import main

    input_path = tmp_path / "selector.json"
    output_path = tmp_path / "risk_coverage.json"
    input_path.write_text(json.dumps(_selector()), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_risk_budgeted_coverage_acquisition.py",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--soft-budget",
            "1",
            "--hard-budget",
            "2",
        ],
    )

    main()

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["input_sha256"]
    assert len(result["ordered_acquisition_queue"]) == 2
    assert result["post_selection_metrics_read"] is False
