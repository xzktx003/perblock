import hashlib
import json

import pytest

from research_propagation.standalone_code_selection import canonical_layout_sha256, load_standalone_selection


def _manifest():
    return {
        "protocol": {"anchor": "anchor", "task": "arc_challenge", "max_context": 8},
        "diagnostic_layers": [0],
        "documents": [{"id": "x", "choices": ["a", "b"], "gold_index": 0,
                       "encoded_options": [{"input_ids": [1, 2], "context_tokens": 1, "choice_characters": 1},
                                           {"input_ids": [1, 3], "context_tokens": 1, "choice_characters": 1}]}],
    }


def _artifacts(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(_manifest()))
    selection = tmp_path / "selection"
    selection.mkdir()
    layout = [{"module": "model.layers.0.proj", "start": 0, "stop": 2,
               "indices": [0, 1], "directions": [-1, 1]}]
    frozen = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "anchor": "anchor",
              "source_sha256": "source", "budget": 2, "atom_count": 2, "layout": layout,
              "layout_sha256": canonical_layout_sha256(layout),
              "selections": {"rule": {"global_ids": [0, 1]}}}
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen))
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest()}))
    return selection, manifest_path


def test_load_standalone_selection_validates_self_contained_layout(tmp_path):
    selection, manifest = _artifacts(tmp_path)
    frozen, checked, dedup = load_standalone_selection(selection, manifest, expected_budget=2)
    assert frozen["atom_count"] == 2
    assert checked["anchor"] == "anchor"
    assert dedup["aliases"] == {"rule": "unique_0"}


def test_load_standalone_selection_rejects_receipt_or_layout_tampering(tmp_path):
    selection, manifest = _artifacts(tmp_path)
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": "bad"}))
    with pytest.raises(ValueError, match="receipt"):
        load_standalone_selection(selection, manifest, expected_budget=2)


def test_load_standalone_selection_default_still_rejects_non_256(tmp_path):
    selection, manifest = _artifacts(tmp_path)
    with pytest.raises(ValueError, match="budget must be 256"):
        load_standalone_selection(selection, manifest)


def test_load_standalone_selection_variable_budgets_accepts_mixed_counts(tmp_path):
    selection, manifest = _artifacts(tmp_path)
    frozen_path = selection / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    frozen["selections"] = {
        "rule128": {"global_ids": list(range(128))},
        "rule3": {"global_ids": [2, 1, 0]},
        "alias3": {"global_ids": [0, 1, 2]},
    }
    frozen["actual_code_counts"] = {"rule128": 128, "rule3": 3, "alias3": 3}
    frozen["atom_count"] = 128
    frozen["layout"] = [{"module": "model.layers.0.proj", "start": 0, "stop": 128,
                         "indices": list(range(128)), "directions": [1] * 128}]
    frozen["layout_sha256"] = canonical_layout_sha256(frozen["layout"])
    frozen_path.write_text(json.dumps(frozen))
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest()}))
    _frozen, _checked, dedup = load_standalone_selection(
        selection,
        manifest,
        expected_budget=None,
        variable_budgets=True,
    )
    assert len(dedup["unique"]) == 2
    assert dedup["aliases"]["rule3"] == dedup["aliases"]["alias3"]
    assert dedup["aliases"]["rule128"] != dedup["aliases"]["rule3"]


def test_load_standalone_selection_variable_budgets_rejects_forged_count(tmp_path):
    selection, manifest = _artifacts(tmp_path)
    frozen_path = selection / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    frozen["actual_code_counts"] = {"rule": 1}
    frozen_path.write_text(json.dumps(frozen))
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="actual_code_counts.*global_ids length"):
        load_standalone_selection(selection, manifest, expected_budget=None, variable_budgets=True)
