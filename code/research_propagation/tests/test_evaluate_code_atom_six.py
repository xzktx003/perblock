import argparse
import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.evaluate_code_atom_six import run_evaluation, validate_rule
from research_propagation.standalone_code_selection import canonical_layout_sha256


def _manifest():
    return {
        "protocol": {"anchor": "anchor-model", "task": "arc_challenge", "max_context": 16},
        "diagnostic_layers": [0],
        "documents": [{
            "id": "doc0",
            "choices": ["A", "B"],
            "gold_index": 0,
            "encoded_options": [
                {"input_ids": [1, 2, 3], "context_tokens": 2, "choice_characters": 1},
                {"input_ids": [1, 2, 4], "context_tokens": 2, "choice_characters": 1},
            ],
        }],
    }


def _write_artifacts(tmp_path: Path, *, rule="greedy", selected_ids=None, variable_budgets=False):
    source_manifest = tmp_path / "manifest.json"
    source_manifest.write_text(json.dumps(_manifest()))
    manifest_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    responses = tmp_path / "responses"
    selection = tmp_path / "selection"
    responses.mkdir()
    selection.mkdir()
    selected_ids = list(range(256)) if selected_ids is None else list(selected_ids)
    atom_count = max(selected_ids) + 1 if selected_ids else 1
    layout = [{"module": "model.layers.0.proj", "start": 0, "stop": atom_count,
               "indices": list(range(atom_count)), "directions": [1] * atom_count}]
    (responses / "summary.json").write_text(json.dumps({
        "protocol": {"manifest_sha256": manifest_hash, "anchor": "anchor-model"},
        "layout": layout,
    }))
    save_file({"responses": torch.zeros(1, atom_count), "scores": torch.zeros(1)}, str(responses / "responses.safetensors"))
    response_hash = hashlib.sha256((responses / "responses.safetensors").read_bytes()).hexdigest()
    frozen = {"manifest_sha256": manifest_hash, "response_sha256": response_hash, "budget": 256,
              "selections": {rule: {"global_ids": selected_ids}}}
    if variable_budgets:
        frozen["actual_code_counts"] = {rule: len(selected_ids)}
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen))
    frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": frozen_hash}))
    return responses, selection, source_manifest, frozen_hash


def _write_standalone_artifacts(tmp_path: Path):
    source_manifest = tmp_path / "standalone_manifest.json"
    source_manifest.write_text(json.dumps(_manifest()))
    manifest_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    selection = tmp_path / "standalone_selection"
    selection.mkdir()
    layout = [{"module": "model.layers.0.proj", "start": 0, "stop": 256,
               "indices": list(range(256)), "directions": [1] * 256}]
    frozen = {"manifest_sha256": manifest_hash, "anchor": "anchor-model", "budget": 256,
              "atom_count": 256, "layout": layout, "layout_sha256": canonical_layout_sha256(layout),
              "selections": {"standalone": {"global_ids": list(range(256))}}}
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen))
    frozen_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": frozen_hash}))
    return selection, source_manifest, frozen_hash


def _rewrite_frozen(selection: Path, updates: dict) -> None:
    frozen_path = selection / "frozen_selection.json"
    frozen = json.loads(frozen_path.read_text())
    frozen.update(updates)
    frozen_path.write_text(json.dumps(frozen))
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest()}))


class TinyPacked(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bits = 3
        self.group_size = 128
        self.infeatures = 256
        self.outfeatures = 1
        self.register_buffer("qweight", pack_weight_codes(torch.full((1, 256), 4, dtype=torch.long)))
        self.register_buffer("qzeros", _pack_zero_codes(torch.full((2, 1), 3), bits=3, packed_words=1))
        self.register_buffer("scales", torch.ones(2, 1))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].proj = TinyPacked()


def test_selected_rule_injects_edited_model_and_restores_after_success(tmp_path):
    responses, selection, source_manifest, frozen_hash = _write_artifacts(tmp_path)
    model = TinyModel()
    seen = {}

    def fake_load(_args):
        return object(), model, None

    def fake_six(args, *, model_bundle):
        _tok, injected, _wrapper = model_bundle
        assert injected is model
        seen["model_key"] = args.model_key
        seen["sample_dir"] = str(args.samples_dir)
        assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 5).all()

    args = argparse.Namespace(responses=responses, selection=selection, source_manifest=source_manifest,
                              rule="greedy", output=tmp_path / "out", max_cuda_memory_gib=None,
                              variable_budgets=False)
    result = run_evaluation(args, load_model_fn=fake_load, six_main_fn=fake_six)
    assert seen["model_key"] == f"code_atom_greedy_{frozen_hash[:12]}"
    assert seen["sample_dir"].endswith("samples")
    assert result["restore_check"] == {"qweight_tensors_restored": 1, "verified_equal": True}
    assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 4).all()
    assert (tmp_path / "out" / "protocol.json").is_file()


def test_selected_rule_restores_when_six_main_raises(tmp_path):
    responses, selection, source_manifest, _frozen_hash = _write_artifacts(tmp_path)
    model = TinyModel()

    def fake_load(_args):
        return object(), model, None

    def raising_six(_args, *, model_bundle):
        assert (unpack_weight_codes(model_bundle[1].model.layers[0].proj.qweight) == 5).all()
        raise RuntimeError("boom")

    args = argparse.Namespace(responses=responses, selection=selection, source_manifest=source_manifest,
                              rule="greedy", output=tmp_path / "out", max_cuda_memory_gib=None,
                              variable_budgets=False)
    with pytest.raises(RuntimeError, match="boom"):
        run_evaluation(args, load_model_fn=fake_load, six_main_fn=raising_six)
    assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 4).all()
    assert (tmp_path / "out" / "protocol.json").is_file()


def test_anchor_rule_does_not_edit_and_unknown_rule_rejected(tmp_path):
    responses, selection, source_manifest, _frozen_hash = _write_artifacts(tmp_path)
    model = TinyModel()
    called = {}

    def fake_load(_args):
        return object(), model, None

    def fake_six(_args, *, model_bundle):
        called["ok"] = True
        assert (unpack_weight_codes(model_bundle[1].model.layers[0].proj.qweight) == 4).all()

    args = argparse.Namespace(responses=responses, selection=selection, source_manifest=source_manifest,
                              rule="anchor", output=tmp_path / "anchor", max_cuda_memory_gib=None,
                              variable_budgets=False)
    result = run_evaluation(args, load_model_fn=fake_load, six_main_fn=fake_six)
    assert called["ok"] is True
    assert result["restore_check"]["qweight_tensors_restored"] == 0

    with pytest.raises(ValueError, match="unknown rule"):
        validate_rule({"selections": {"greedy": {"global_ids": list(range(256))}}}, "missing")


def test_validate_rule_default_rejects_non_256_and_variable_accepts_actual_count():
    frozen = {"selections": {"short": {"global_ids": list(range(128))}}, "actual_code_counts": {"short": 128}}
    with pytest.raises(ValueError, match="exactly 256"):
        validate_rule(frozen, "short")
    assert validate_rule(frozen, "short", variable_budgets=True) == list(range(128))
    forged = {"selections": {"short": {"global_ids": list(range(128))}}, "actual_code_counts": {"short": 127}}
    with pytest.raises(ValueError, match="actual_code_counts.*global_ids length"):
        validate_rule(forged, "short", variable_budgets=True)


def test_variable_budget_six_run_accepts_128_rule(tmp_path):
    responses, selection, source_manifest, _frozen_hash = _write_artifacts(
        tmp_path,
        selected_ids=range(128),
        variable_budgets=True,
    )
    model = TinyModel()

    def fake_load(_args):
        return object(), model, None

    def fake_six(_args, *, model_bundle):
        codes = unpack_weight_codes(model_bundle[1].model.layers[0].proj.qweight)
        assert (codes[0, :128] == 5).all()
        assert (codes[0, 128:] == 4).all()

    args = argparse.Namespace(responses=responses, selection=selection, source_manifest=source_manifest,
                              rule="greedy", output=tmp_path / "variable_out", max_cuda_memory_gib=None,
                              variable_budgets=True)
    result = run_evaluation(args, load_model_fn=fake_load, six_main_fn=fake_six)
    assert result["protocol"]["variable_budgets"] is True
    assert result["protocol"]["actual_code_counts"] == {"greedy": 128}
    assert result["protocol"]["selected_actual_code_count"] == 128
    assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 4).all()


def test_variable_budget_six_run_rejects_forged_actual_count(tmp_path):
    responses, selection, source_manifest, _frozen_hash = _write_artifacts(
        tmp_path,
        selected_ids=range(128),
        variable_budgets=True,
    )
    _rewrite_frozen(selection, {"actual_code_counts": {"greedy": 127}})
    args = argparse.Namespace(responses=responses, selection=selection, source_manifest=source_manifest,
                              rule="greedy", output=tmp_path / "bad_variable_out", max_cuda_memory_gib=None,
                              variable_budgets=True)
    with pytest.raises(ValueError, match="actual_code_counts.*global_ids length"):
        run_evaluation(args, load_model_fn=lambda _args: (_ for _ in ()).throw(AssertionError("should not load")))


def test_self_contained_selection_needs_no_response_artifact(tmp_path):
    selection, source_manifest, frozen_hash = _write_standalone_artifacts(tmp_path)
    model = TinyModel()

    def fake_load(_args):
        return object(), model, None

    def fake_six(args, *, model_bundle):
        assert args.model_key == f"code_atom_standalone_{frozen_hash[:12]}"
        assert (unpack_weight_codes(model_bundle[1].model.layers[0].proj.qweight) == 5).all()

    args = argparse.Namespace(responses=None, selection=selection, source_manifest=source_manifest,
                              rule="standalone", output=tmp_path / "standalone_out", max_cuda_memory_gib=None,
                              variable_budgets=False)
    result = run_evaluation(args, load_model_fn=fake_load, six_main_fn=fake_six)
    assert result["protocol"]["self_contained_selection"] is True
    assert result["protocol"]["responses_safetensors_sha256"] is None
    assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 4).all()
