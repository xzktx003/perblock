import json
import subprocess
import sys

import pytest

from research_propagation.evaluate_acquisition_prediction import (
    evaluate,
    kendall_tau_b,
    spearman,
)


def sample_probe():
    return {
        "validation_or_test_input": None,
        "selected_blocks": [0, 2],
        "summary": [
            {
                "block": 0,
                "acquisition_score": 0.50,
                "repair_upper_bound_mean": 0.10,
                "reconstruction_norm_mean": 0.30,
            },
            {
                "block": 1,
                "acquisition_score": 0.20,
                "repair_upper_bound_mean": 0.90,
                "reconstruction_norm_mean": 0.40,
            },
            {
                "block": 2,
                "acquisition_score": 0.50,
                "repair_upper_bound_mean": 0.80,
                "reconstruction_norm_mean": 0.20,
            },
            {
                "block": 3,
                "acquisition_score": 0.10,
                "repair_upper_bound_mean": 0.70,
                "reconstruction_norm_mean": 0.90,
            },
        ],
    }


def sample_oracle():
    return {
        "blocks": [
            {"block": 0, "oracle_gain": 10.0},
            {"block": 1, "oracle_gain": 1.0},
            {"block": 2, "oracle_gain": 8.0},
            {"block": 3, "oracle_gain": 3.0},
        ],
    }


def test_rank_correlations_handle_ties():
    assert spearman([1.0, 1.0, 2.0], [1.0, 1.0, 3.0]) == pytest.approx(1.0)
    assert kendall_tau_b([1.0, 1.0, 2.0], [1.0, 1.0, 3.0]) == pytest.approx(1.0)
    assert kendall_tau_b([1.0, 1.0, 2.0], [3.0, 3.0, 1.0]) == pytest.approx(-1.0)


def test_evaluate_equal_budget_rules_and_frozen_rauba_selection():
    result = evaluate(sample_probe(), sample_oracle(), budget=2)

    assert result["block_count"] == 4
    assert result["leakage_checks"] == {"no_test_fields": True}
    assert result["rules"]["rauba"]["selected_blocks"] == [0, 2]
    assert result["rules"]["rauba"]["recall_at_k"] == 1.0
    assert result["rules"]["rauba"]["top_k_utility_regret"] == pytest.approx(0.0)
    assert result["rules"]["rauba"]["ndcg_at_k"] == pytest.approx(1.0)

    assert result["rules"]["riub"]["selected_blocks"] == [1, 2]
    assert result["rules"]["riub"]["top_k_utility_regret"] == pytest.approx(9.0)
    assert result["rules"]["local_error"]["selected_blocks"] == [3, 1]
    assert result["rules"]["depth_prefix"]["selected_blocks"] == [0, 1]
    assert result["rules"]["frozen_rauba_selection"]["selected_blocks"] == [0, 2]
    assert result["best_rule_by_top_k_regret"] in {"frozen_rauba_selection", "rauba"}


def test_rejects_test_leakage_except_null_legacy_sentinel():
    probe = sample_probe()
    probe["summary"][0]["test_accuracy"] = 0.7
    with pytest.raises(ValueError, match="test field"):
        evaluate(probe, sample_oracle(), budget=2)

    probe = sample_probe()
    probe["validation_or_test_input"] = "wikitext:test"
    with pytest.raises(ValueError, match="test field"):
        evaluate(probe, sample_oracle(), budget=2)


def test_rejects_block_universe_mismatch_and_noncontiguous_blocks():
    oracle = sample_oracle()
    oracle["blocks"] = oracle["blocks"][:-1]
    with pytest.raises(ValueError, match="block universe mismatch"):
        evaluate(sample_probe(), oracle, budget=2)

    probe = sample_probe()
    probe["summary"][3]["block"] = 4
    oracle = sample_oracle()
    oracle["blocks"][3]["block"] = 4
    with pytest.raises(ValueError, match="contiguous zero-based"):
        evaluate(probe, oracle, budget=2)


def test_cli_writes_json_report(tmp_path):
    probe_path = tmp_path / "probe.json"
    oracle_path = tmp_path / "oracle.json"
    output_path = tmp_path / "prediction.json"
    probe_path.write_text(json.dumps(sample_probe()))
    oracle_path.write_text(json.dumps(sample_oracle()))

    completed = subprocess.run(
        [
            sys.executable,
            "code/research_propagation/evaluate_acquisition_prediction.py",
            "--probe-summary",
            str(probe_path),
            "--oracle-gains",
            str(oracle_path),
            "--budget",
            "2",
            "--output",
            str(output_path),
        ],
        check=True,
        text=True,
        capture_output=True,
    )

    printed = json.loads(completed.stdout)
    written = json.loads(output_path.read_text())
    assert printed == written
    assert written["rules"]["rauba"]["kendall_tau_b"] is not None
