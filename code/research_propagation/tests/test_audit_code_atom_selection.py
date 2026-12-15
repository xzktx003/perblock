import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    deduplicate_selections,
    phase_metrics,
    restore_selection_actions,
    selected_response_tensor,
    split_phase_metrics,
    tensor_scores_by_document,
    validate_actual_code_counts,
    validate_layout,
    validate_sources,
)
from research_propagation.compose_gptq_blocks import _pack_zero_codes


def test_build_selected_bank_maps_global_ids_through_layout():
    layout = [
        {"module": "model.layers.0.a", "start": 0, "stop": 3, "indices": [10, 11, 12], "directions": [1, -1, 1]},
        {"module": "model.layers.7.b", "start": 3, "stop": 5, "indices": [20, 21], "directions": [-1, 1]},
    ]
    bank = build_selected_bank(layout, [4, 1, 0])
    assert torch.equal(bank["model.layers.0.a.indices"], torch.tensor([10, 11]))
    assert torch.equal(bank["model.layers.0.a.directions"], torch.tensor([1, -1]))
    assert torch.equal(bank["model.layers.7.b.indices"], torch.tensor([21]))
    assert torch.equal(bank["model.layers.7.b.directions"], torch.tensor([1]))
    with pytest.raises(ValueError, match="out of layout"):
        build_selected_bank(layout, [5])


def test_validate_layout_rejects_gaps_and_bad_lengths():
    layout = [
        {"module": "model.layers.0.a", "start": 0, "stop": 2, "indices": [1, 2], "directions": [1, -1]},
        {"module": "model.layers.1.b", "start": 2, "stop": 3, "indices": [3], "directions": [1]},
    ]
    validate_layout(layout, atom_count=3)
    bad = [dict(layout[0]), dict(layout[1], start=3)]
    with pytest.raises(ValueError, match="contiguous"):
        validate_layout(bad, atom_count=4)
    bad = [dict(layout[0], stop=3), layout[1]]
    with pytest.raises(ValueError, match="start/stop"):
        validate_layout(bad)


def test_deduplicate_selections_keeps_aliases_for_identical_sets():
    selections = {
        "static": {"global_ids": [3, 1, 2]},
        "diagonal": {"global_ids": [2, 3, 1]},
        "greedy": {"global_ids": [1, 4, 5]},
    }
    result = deduplicate_selections(selections, expected_budget=3)
    assert len(result["unique"]) == 2
    assert result["aliases"]["static"] == result["aliases"]["diagonal"]
    assert result["aliases"]["greedy"] != result["aliases"]["static"]
    with pytest.raises(ValueError, match="unique"):
        deduplicate_selections({"bad": {"global_ids": [1, 1, 2]}}, expected_budget=3)


def test_variable_budget_counts_validate_and_deduplicate_mixed_lengths():
    selections = {
        "rule128": {"global_ids": list(range(128))},
        "rule3": {"global_ids": [9, 7, 8]},
        "alias3": {"global_ids": [7, 8, 9]},
    }
    frozen = {"selections": selections, "actual_code_counts": {"rule128": 128, "rule3": 3, "alias3": 3}}
    assert validate_actual_code_counts(frozen) == {"rule128": 128, "rule3": 3, "alias3": 3}
    result = deduplicate_selections(selections, expected_budget=None)
    assert len(result["unique"]) == 2
    assert result["aliases"]["rule3"] == result["aliases"]["alias3"]
    assert result["aliases"]["rule128"] != result["aliases"]["rule3"]

    forged = {"selections": selections, "actual_code_counts": {"rule128": 127, "rule3": 3, "alias3": 3}}
    with pytest.raises(ValueError, match="actual_code_counts.*global_ids length"):
        validate_actual_code_counts(forged)

    missing_key = {"selections": selections, "actual_code_counts": {"rule128": 128, "rule3": 3}}
    with pytest.raises(ValueError, match="keys"):
        validate_actual_code_counts(missing_key)

    for invalid_count in (128.5, "128", True):
        bad_type = {"selections": {"rule128": selections["rule128"]}, "actual_code_counts": {"rule128": invalid_count}}
        with pytest.raises(ValueError, match="positive integers"):
            validate_actual_code_counts(bad_type)


def test_tensor_scores_and_selected_response_follow_manifest_order():
    metadata = {
        "rows": [
            {"id": "b", "option_index": 0},
            {"id": "a", "option_index": 1},
            {"id": "a", "option_index": 0},
            {"id": "b", "option_index": 1},
        ]
    }
    docs = [
        {"id": "a", "phase": "construction", "encoded_options": [{}, {}], "gold_index": 0},
        {"id": "b", "phase": "audit", "encoded_options": [{}, {}], "gold_index": 1},
    ]
    records = tensor_scores_by_document(metadata, torch.tensor([10.0, 21.0, 20.0, 11.0]), docs)
    assert records[0]["scores"] == [20.0, 21.0]
    assert records[1]["scores"] == [10.0, 11.0]
    responses = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    selected = selected_response_tensor(metadata, responses, docs, [0, 1])
    torch.testing.assert_close(selected, torch.tensor([[33.0, 22.0], [11.0, 44.0]], dtype=torch.float64))


def test_phase_metrics_report_ce_correct_harmful_beneficial():
    docs = [
        {"phase": "construction", "gold_index": 0},
        {"phase": "construction", "gold_index": 1},
        {"phase": "audit", "gold_index": 0},
    ]
    anchor = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 1.0]], dtype=torch.float64)
    post = torch.tensor([[0.0, 2.0], [0.0, 3.0], [2.0, 0.0]], dtype=torch.float64)
    result = phase_metrics(post, docs, anchor)
    assert result["correct"] == 2
    assert result["harmful_vs_anchor"] == 1
    assert result["beneficial_vs_anchor"] == 1
    assert result["ce"] == pytest.approx(float(F.cross_entropy(post, torch.tensor([0, 1, 0]))))
    split = split_phase_metrics(post, docs, anchor)
    assert split["construction"]["total"] == 2
    assert split["audit"]["beneficial_vs_anchor"] == 1
    with pytest.raises(ValueError, match="finite"):
        phase_metrics(torch.tensor([[float("nan"), 0.0]]), [{"gold_index": 0}])


class TinyPacked(torch.nn.Module):
    def __init__(self, codes):
        super().__init__()
        self.bits = 3
        self.group_size = 32
        self.infeatures = 32
        self.outfeatures = 1
        self.register_buffer("qweight", pack_weight_codes(codes))
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((1, 1), 3), bits=3, packed_words=1))
        self.register_buffer("scales", torch.tensor([[0.25]], dtype=torch.float32))


def test_apply_selection_actions_restores_selected_modules_only():
    first = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    second = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    modules = {"model.layers.0.first": first, "model.layers.1.second": second}
    bank = {
        "model.layers.0.first.indices": torch.tensor([5]),
        "model.layers.0.first.directions": torch.tensor([1]),
        "model.layers.1.second.indices": torch.tensor([6]),
        "model.layers.1.second.directions": torch.tensor([-1]),
    }
    originals, checks = apply_selection_actions(modules, bank, expected_group_size=32)
    assert [row["layer"] for row in checks] == [0, 1]
    assert unpack_weight_codes(first.qweight)[0, 5] == 5
    assert unpack_weight_codes(second.qweight)[0, 6] == 3
    restore = restore_selection_actions(modules, originals)
    assert restore == {"qweight_tensors_restored": 2, "verified_equal": True}
    assert (unpack_weight_codes(first.qweight) == 4).all()
    assert (unpack_weight_codes(second.qweight) == 4).all()


def test_apply_selection_actions_rolls_back_previous_layer_on_later_failure():
    first = TinyPacked(torch.full((1, 32), 4, dtype=torch.long))
    second = TinyPacked(torch.full((1, 32), 7, dtype=torch.long))
    modules = {"model.layers.0.first": first, "model.layers.1.second": second}
    bank = {
        "model.layers.0.first.indices": torch.tensor([5]),
        "model.layers.0.first.directions": torch.tensor([1]),
        "model.layers.1.second.indices": torch.tensor([6]),
        "model.layers.1.second.directions": torch.tensor([1]),
    }
    first_original = first.qweight.clone()
    second_original = second.qweight.clone()
    with pytest.raises(ValueError, match="outside"):
        apply_selection_actions(modules, bank, expected_group_size=32)
    assert torch.equal(first.qweight, first_original)
    assert torch.equal(second.qweight, second_original)


def test_validate_sources_checks_manifest_response_and_budget_hashes(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"x": 1}))
    responses_dir = tmp_path / "responses"
    selection_dir = tmp_path / "selection"
    responses_dir.mkdir()
    selection_dir.mkdir()
    save_file({"responses": torch.zeros(1, 1), "scores": torch.zeros(1)}, str(responses_dir / "responses.safetensors"))
    import hashlib

    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    response_hash = hashlib.sha256((responses_dir / "responses.safetensors").read_bytes()).hexdigest()
    frozen_path = selection_dir / "frozen_selection.json"
    frozen_path.write_text("{}")
    frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    (selection_dir / "audit.json").write_text(json.dumps({"frozen_selection_sha256": frozen_hash}))
    manifest.write_text(json.dumps({"protocol": {"anchor": "anchor"}}))
    manifest_hash = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = {"protocol": {"manifest_sha256": manifest_hash, "anchor": "anchor"}}
    frozen = {"manifest_sha256": manifest_hash, "response_sha256": response_hash, "budget": 2,
              "selections": {"static": {"global_ids": [0, 1]}}}
    validate_sources(responses_dir, selection_dir, manifest, metadata, frozen, expected_budget=2)
    with pytest.raises(ValueError, match="budget must be 256"):
        validate_sources(responses_dir, selection_dir, manifest, metadata, frozen)
    variable_frozen = {
        **frozen,
        "budget": 999,
        "selections": {
            "short": {"global_ids": [0]},
            "pair": {"global_ids": [0, 1]},
        },
        "actual_code_counts": {"short": 1, "pair": 2},
    }
    validate_sources(responses_dir, selection_dir, manifest, metadata, variable_frozen, expected_budget=None, variable_budgets=True)
    frozen["response_sha256"] = "bad"
    with pytest.raises(ValueError, match="response hash"):
        validate_sources(responses_dir, selection_dir, manifest, metadata, frozen, expected_budget=2)
    frozen["response_sha256"] = response_hash
    (selection_dir / "audit.json").write_text(json.dumps({"frozen_selection_sha256": "bad"}))
    with pytest.raises(ValueError, match="frozen_selection_sha256"):
        validate_sources(responses_dir, selection_dir, manifest, metadata, frozen, expected_budget=2)
