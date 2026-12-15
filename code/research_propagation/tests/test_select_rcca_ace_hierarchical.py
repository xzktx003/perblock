import json

import pytest

from research_propagation.select_rcca_ace_hierarchical import select


def _ace():
    return {
        "method": "ace",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "soft_max_generate": 2,
        "hard_max_generate": 3,
        "ordered_acquisition_queue": [4, 1, 3],
    }


def _rcca(rejected=(0, 2, 3)):
    intervals = {
        str(i): {
            "precertificate_rejected": i in rejected,
            "net_benefit_ucb": 1.0 if i not in rejected else -1.0,
        }
        for i in range(5)
    }
    return {
        "method": "rcca",
        "selection_split": "train",
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
        "ordered_acquisition_queue": [1, 4],
        "intervals": intervals,
    }


def test_intersection_preserves_ace_order_and_shortens_queue():
    out = select(_ace(), _rcca())
    assert out["ordered_acquisition_queue"] == [4, 1]
    assert out["initial_exploitation_blocks"] == [4, 1]
    assert out["reserved_exploration_blocks"] == []
    assert out["screening"]["queue_shortfall"] == 1
    assert out["quality_metrics_read"] is False


def test_rcca_eligible_set_can_fill_ace_queue_deterministically():
    out = select(_ace(), _rcca(rejected=(0, 2)))
    assert out["ordered_acquisition_queue"] == [4, 1, 3]
    assert out["initial_exploitation_blocks"] == [4, 1]
    assert out["reserved_exploration_blocks"] == [3]


def test_rejects_missing_train_only_provenance():
    bad = _rcca()
    bad["heldout_or_test_read"] = True
    with pytest.raises(ValueError):
        select(_ace(), bad)


def test_rejects_legacy_risk_interval_without_explicit_gate():
    bad = _rcca()
    del bad["intervals"]["1"]["precertificate_rejected"]
    with pytest.raises(ValueError):
        select(_ace(), bad)


def test_cli_writes_auditable_json(tmp_path):
    ace_path = tmp_path / "ace.json"
    rcca_path = tmp_path / "rcca.json"
    output = tmp_path / "out.json"
    ace_path.write_text(json.dumps(_ace()), encoding="utf-8")
    rcca_path.write_text(json.dumps(_rcca()), encoding="utf-8")
    from research_propagation.select_rcca_ace_hierarchical import main
    import sys

    argv = sys.argv
    try:
        sys.argv = [
            "select_rcca_ace_hierarchical",
            "--ace-selector",
            str(ace_path),
            "--rcca-selector",
            str(rcca_path),
            "--output",
            str(output),
        ]
        main()
    finally:
        sys.argv = argv
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["method"] == "RAUBA-RCCA-ACE-hierarchical-v1"
    assert payload["input_ace_selector_sha256"]
    assert payload["input_rcca_selector_sha256"]
