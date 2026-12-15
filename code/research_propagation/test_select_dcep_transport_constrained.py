import json
from pathlib import Path

import pytest

from research_propagation.select_dcep_transport_constrained import main


def _probe(tmp_path: Path, *, heldout: bool = False) -> Path:
    payload = {
        "scores": [
            {"block": 0, "score": 0.4, "standard_error": 0.01},
            {"block": 1, "score": 0.3, "standard_error": 0.01},
            {"block": 2, "score": 0.2, "standard_error": 0.01},
            {"block": 3, "score": 0.1, "standard_error": 0.01},
        ],
        "residual_norm": [0.1, 0.1, 0.1, 10.0],
        "input_audit": {"heldout_or_test_read": heldout, "selection_split": "train"},
    }
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_transport_selector_respects_budget_and_train_only(tmp_path, monkeypatch):
    probe = _probe(tmp_path)
    output = tmp_path / "selection.json"
    monkeypatch.setattr("sys.argv", ["selector", "--probe", str(probe), "--output", str(output), "--k", "2"])
    main()
    result = json.loads(output.read_text())
    assert result["selected_blocks"] == [0, 1]
    assert result["selected_transport_risk"] <= result["transport_budget"]
    assert result["heldout_or_test_read"] is False


def test_transport_selector_rejects_heldout_probe(tmp_path, monkeypatch):
    probe = _probe(tmp_path, heldout=True)
    output = tmp_path / "selection.json"
    monkeypatch.setattr("sys.argv", ["selector", "--probe", str(probe), "--output", str(output)])
    with pytest.raises(ValueError, match="train-only"):
        main()
