from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.select_rc2a_risk_precert_policy import (  # noqa: E402
    METHOD,
    dominance_stop,
    main,
    select,
)


def _selector_payload() -> dict:
    return {
        "method": "rc2a-train-only-selector",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "candidate_checkpoint_written": False,
        "feature_scales": {"first_order_gain": 1.0, "residual_alignment": 1.0, "curvature_price": 1.0},
        "all_blocks": [
            {
                "block": 0,
                "score_mean": 0.85,
                "score_lcb": 0.80,
                "score_ucb": 0.90,
                "score_standard_error": 0.01,
                "residual_alignment_mean": 1.0,
                "curvature_price_mean": 0.10,
            },
            {
                "block": 1,
                "score_mean": 0.75,
                "score_lcb": 0.70,
                "score_ucb": 0.80,
                "score_standard_error": 0.50,
                "residual_alignment_mean": 0.01,
                "curvature_price_mean": 10.0,
            },
            {
                "block": 2,
                "score_mean": 0.20,
                "score_lcb": 0.10,
                "score_ucb": 0.60,
                "score_standard_error": 0.05,
                "residual_alignment_mean": 0.50,
                "curvature_price_mean": 0.20,
            },
        ],
    }


def test_selector_json_all_blocks_still_rejects_quality_or_heldout_leakage() -> None:
    payload = _selector_payload()
    payload["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="quality_metrics_read"):
        select(payload, soft_budget=1, hard_budget=2)

    nested = _selector_payload()
    nested["all_blocks"][0]["heldout_metric"] = {"wiki_ppl": 10.0}
    with pytest.raises(ValueError, match="heldout|metric"):
        select(nested, soft_budget=1, hard_budget=2)


def test_risk_precertificate_keeps_low_risk_candidate_and_rejects_high_risk_candidate() -> None:
    result = select(
        _selector_payload(),
        soft_budget=1,
        hard_budget=2,
        risk_weight=0.1,
    )

    assert result["method"] == METHOD
    assert result["ordered_acquisition_queue"] == [0, 2]
    assert 1 in result["precertificate_rejected_blocks"]
    rows = {row["block"]: row for row in result["risk_rows"]}
    assert rows[0]["risk_adjusted_lcb"] > rows[2]["risk_adjusted_lcb"]
    assert rows[1]["precertificate_rejected"] is True
    assert all(row["block"] != 1 for row in result["coverage_trace"])
    assert "proxy_mean" in result["intervals"]["0"]
    assert "proxy_ucb" in result["intervals"]["0"]
    assert result["intervals"]["1"]["precertificate_rejected"] is True


def test_dominance_stop_conditions() -> None:
    stopped = dominance_stop(accepted_lcb=0.5, remaining_net_ucb={1: 0.1, 2: 0.4})
    assert stopped["stop"] is True
    assert stopped["reason"] == "all_remaining_dominated"
    assert stopped["conditional_on_proxy_upper_bound"] is True

    not_stopped = dominance_stop(accepted_lcb=0.5, remaining_net_ucb={1: 0.6, 2: 0.4})
    assert not_stopped["stop"] is False
    assert not_stopped["reason"] == "remaining_candidate_not_dominated"


def test_budget_and_unique_queue_invariants() -> None:
    result = select(_selector_payload(), soft_budget=1, hard_budget=3, risk_weight=0.1)
    queue = result["ordered_acquisition_queue"]
    assert len(queue) <= 3
    assert len(queue) == result["candidate_budget"]
    assert len(set(queue)) == len(queue)
    assert result["soft_max_generate"] == 1
    assert result["hard_max_generate"] == 3
    assert set(queue).isdisjoint(result["precertificate_rejected_blocks"])
    assert result["screening"]["screened_out_block_count"] == 1

    with pytest.raises(ValueError, match="hard_budget >= soft_budget"):
        select(_selector_payload(), soft_budget=2, hard_budget=1)
    with pytest.raises(ValueError, match="hard_budget cannot exceed depth"):
        select(_selector_payload(), soft_budget=1, hard_budget=4)


def test_cli_writes_reproducible_train_only_fields(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "selector.json"
    output_path = tmp_path / "risk_precert.json"
    input_path.write_text(json.dumps(_selector_payload()), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_rc2a_risk_precert_policy.py",
            "--probe",
            str(input_path),
            "--output",
            str(output_path),
            "--soft-budget",
            "1",
            "--hard-budget",
            "2",
            "--risk-weight",
            "0.1",
        ],
    )

    main()

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["method"] == METHOD
    assert result["input_probe_sha256"]
    assert result["heldout_or_test_read"] is False
    assert result["quality_metrics_read"] is False
    assert len(result["ordered_acquisition_queue"]) == 2
    assert result["intervals"][str(result["ordered_acquisition_queue"][0])]["proxy_ucb"]
    assert "quality" not in json.dumps(result["coverage_trace"]).lower()
