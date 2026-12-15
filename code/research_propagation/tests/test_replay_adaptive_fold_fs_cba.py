from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.replay_adaptive_fold_fs_cba import (  # noqa: E402
    replay_adaptive_fold_certificate,
)


def _selector() -> dict:
    return {
        "method": "synthetic-train-selector",
        "selection_split": "train",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "candidate_checkpoint_written": False,
        "ordered_acquisition_queue": [3, 1],
        "intervals": {
            "3": {"proxy_mean": 1.0, "proxy_ucb": 1.1},
            "1": {"proxy_mean": 0.5, "proxy_ucb": 0.6},
        },
    }


def _probe() -> dict:
    records = []
    gains = {3: [0.01, 0.012, 0.011, 0.010], 1: [-0.01, -0.008, -0.009, -0.011]}
    for fold in range(4):
        records.append(
            {
                "segment": fold,
                "blocks": [
                    {"block": block, "fold": fold, "nll_gain": values[fold]}
                    for block, values in gains.items()
                ],
            }
        )
    return {
        "method": "synthetic-validation-probe",
        "dataset": "synthetic:validation",
        "quality_metrics_read": False,
        "heldout_or_test_read": False,
        "validation_or_test_input": "synthetic:validation",
        "records": records,
        "cost": {"elapsed_seconds": 40.0},
    }


def test_replay_accepts_after_minimum_prefix_and_matches_full_decision() -> None:
    result = replay_adaptive_fold_certificate(
        _selector(),
        _probe(),
        fold_schedule=(1, 2, 3, 4),
        min_folds=2,
        confidence_z=1.0,
    )

    assert result["accepted_block"] == 3
    trace = result["traces"][0]
    assert trace["status"] == "certificate_stop"
    assert trace["candidate_decision"] == "accept"
    assert trace["folds_used"] == 2
    assert trace["decision_matches_full_probe"] is True
    assert result["certificate"]["all_decisions_match_full_probe"] is True
    assert result["cost"]["charged_fold_count"] == 2
    assert result["cost"]["counterfactual_saved_seconds"] == pytest.approx(30.0)


def test_replay_rejects_first_block_then_accepts_next_block() -> None:
    selector = _selector()
    probe = _probe()
    # Force the first queue block to be clearly negative and the second one
    # positive, so the replay exercises queue-prefix progression.
    for record in probe["records"]:
        for row in record["blocks"]:
            if row["block"] == 3:
                row["nll_gain"] = -0.02
            elif row["block"] == 1:
                row["nll_gain"] = 0.02
    result = replay_adaptive_fold_certificate(selector, probe, min_folds=2)

    assert result["accepted_block"] == 1
    assert result["rejected_blocks"] == [3]
    assert [trace["status"] for trace in result["traces"][:2]] == ["reject", "certificate_stop"]
    assert result["traces"][1]["candidate_decision"] == "accept"
    assert result["traces"][0]["decision_matches_full_probe"] is True


def test_replay_rejects_quality_or_duplicate_fold_inputs() -> None:
    probe = _probe()
    probe["quality_metrics_read"] = True
    with pytest.raises(ValueError, match="forbidden test/quality"):
        replay_adaptive_fold_certificate(_selector(), probe)

    probe = _probe()
    probe["records"][1]["blocks"][0]["fold"] = 0
    with pytest.raises(ValueError, match="duplicate validation folds"):
        replay_adaptive_fold_certificate(_selector(), probe)


def test_prefix_acceptance_vs_full_rejection_is_exposed() -> None:
    probe = _probe()
    values = [0.02, 0.02, -0.10, -0.10]
    for record in probe["records"]:
        for row in record["blocks"]:
            if row["block"] == 3:
                row["nll_gain"] = values[row["fold"]]
    result = replay_adaptive_fold_certificate(_selector(), probe)

    trace = result["traces"][0]
    assert trace["candidate_decision"] == "accept"
    assert trace["decision_matches_full_probe"] is False
    assert result["certificate"]["full_certificate"]["accepted_blocks"] == []


def test_prefix_rejection_vs_full_acceptance_is_exposed() -> None:
    probe = _probe()
    values = [-0.02, -0.02, 0.10, 0.10]
    for record in probe["records"]:
        for row in record["blocks"]:
            if row["block"] == 3:
                row["nll_gain"] = values[row["fold"]]
            elif row["block"] == 1:
                row["nll_gain"] = -0.02
    result = replay_adaptive_fold_certificate(_selector(), probe)

    trace = result["traces"][0]
    assert trace["candidate_decision"] == "reject"
    assert trace["decision_matches_full_probe"] is False


def test_observed_candidate_acceptance_can_remain_unresolved() -> None:
    selector = _selector()
    selector["intervals"]["1"] = {"proxy_mean": 100.0, "proxy_ucb": 100.0}
    probe = _probe()
    for record in probe["records"]:
        record["blocks"] = [row for row in record["blocks"] if row["block"] == 3]
    result = replay_adaptive_fold_certificate(selector, probe)

    assert result["accepted_block"] == 3
    assert result["certificate"]["afs_stop"] is False
    assert result["certificate"]["status"] == "candidate_accepted_but_certificate_unresolved"


def test_single_fold_minimum_is_rejected_as_exploratory_only() -> None:
    with pytest.raises(ValueError, match=r"min_folds must lie in \[2"):
        replay_adaptive_fold_certificate(_selector(), _probe(), min_folds=1)


def test_replay_result_is_json_serializable() -> None:
    result = replay_adaptive_fold_certificate(_selector(), _probe())
    json.dumps(result)
