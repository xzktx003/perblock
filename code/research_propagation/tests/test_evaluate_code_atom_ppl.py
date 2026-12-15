import math
import hashlib
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

import research_propagation.evaluate_code_atom_ppl as ppl_runner
from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _pack_zero_codes
from research_propagation.evaluate_code_atom_ppl import (
    evaluate_input_ids,
    load_ppl_inputs,
    shifted_nll_sum_from_logits,
)
from research_propagation.standalone_code_selection import canonical_layout_sha256


def test_shifted_nll_sum_matches_evaluate_ppl_protocol():
    ids = torch.tensor([[0, 1, 2] + [0] * 2045])
    logits = torch.full((1, 2048, 3), -2.0)
    logits[0, 0, 1] = 4.0
    logits[0, 1, 2] = 5.0
    logits[0, 2:, 0] = 6.0
    expected = F.cross_entropy(logits[:, :-1].float().reshape(-1, 3), ids[:, 1:].reshape(-1), reduction="sum")
    nll_sum, tokens = shifted_nll_sum_from_logits(logits, ids)
    assert tokens == 2047
    assert nll_sum == pytest.approx(float(expected))
    shifted_wrong = logits.clone()
    shifted_wrong[0, 0] = torch.tensor([4.0, -2.0, -2.0])
    assert shifted_nll_sum_from_logits(shifted_wrong, ids)[0] > nll_sum


def test_load_ppl_inputs_requires_exact_frozen_shapes_and_integer_ids(tmp_path):
    path = tmp_path / "inputs.safetensors"
    save_file({
        "wiki": torch.zeros(146, 2048, dtype=torch.long),
        "c4": torch.zeros(128, 2048, dtype=torch.int32),
    }, str(path))
    loaded = load_ppl_inputs(path)
    assert tuple(loaded["wiki"].shape) == (146, 2048)
    assert loaded["c4"].dtype == torch.long
    bad_shape = tmp_path / "bad_shape.safetensors"
    save_file({
        "wiki": torch.zeros(145, 2048, dtype=torch.long),
        "c4": torch.zeros(128, 2048, dtype=torch.long),
    }, str(bad_shape))
    with pytest.raises(ValueError, match="wiki input ids"):
        load_ppl_inputs(bad_shape)
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    save_file({
        "wiki": torch.zeros(146, 2048),
        "c4": torch.zeros(128, 2048, dtype=torch.long),
    }, str(bad_dtype))
    with pytest.raises(ValueError, match="integer"):
        load_ppl_inputs(bad_dtype)


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, input_ids, use_cache=False):
        self.calls += 1
        logits = torch.full((*input_ids.shape, 3), -5.0)
        logits[:, :, 0] = 5.0
        return type("Output", (), {"logits": logits})()


def test_evaluate_input_ids_reports_segment_results_and_ppl():
    ids = torch.zeros(2, 2048, dtype=torch.long)
    result = evaluate_input_ids(TinyLM(), ids, torch.device("cpu"), dataset="toy")
    assert result["segments"] == 2
    assert result["tokens"] == 2 * 2047
    assert len(result["segment_results"]) == 2
    assert all(row["tokens"] == 2047 for row in result["segment_results"])
    assert result["perplexity"] == pytest.approx(math.exp(result["mean_nll"]))
    assert len(result["segment_results"][0]["input_sha256"]) == 64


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


def test_ppl_variable_budgets_reports_mixed_actual_counts_without_gpu(tmp_path, monkeypatch):
    source_manifest = tmp_path / "manifest.json"
    source_manifest.write_text(json.dumps(_manifest()))
    manifest_hash = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
    selection = tmp_path / "selection"
    selection.mkdir()
    layout = [{"module": "model.layers.0.proj", "start": 0, "stop": 128,
               "indices": list(range(128)), "directions": [1] * 128}]
    frozen = {
        "manifest_sha256": manifest_hash,
        "anchor": "anchor-model",
        "budget": 256,
        "atom_count": 128,
        "layout": layout,
        "layout_sha256": canonical_layout_sha256(layout),
        "selections": {
            "rule128": {"global_ids": list(range(128))},
            "rule3": {"global_ids": [0, 1, 2]},
        },
        "actual_code_counts": {"rule128": 128, "rule3": 3},
    }
    frozen_path = selection / "frozen_selection.json"
    frozen_path.write_text(json.dumps(frozen))
    (selection / "audit.json").write_text(json.dumps({"frozen_selection_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest()}))
    inputs = tmp_path / "inputs.safetensors"
    save_file({
        "wiki": torch.zeros(146, 2048, dtype=torch.long),
        "c4": torch.zeros(128, 2048, dtype=torch.long),
    }, str(inputs))

    model = TinyModel()
    states_seen = []

    def fake_evaluate_state(_model, _inputs, _device):
        states_seen.append(unpack_weight_codes(model.model.layers[0].proj.qweight).clone())
        return {"toy": {"perplexity": 1.0, "segments": 0, "tokens": 0}}

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(ppl_runner, "load_checkpoint", lambda *args, **kwargs: (model, None))
    monkeypatch.setattr(ppl_runner, "evaluate_state", fake_evaluate_state)
    monkeypatch.setattr(
        "sys.argv",
        [
            "evaluate_code_atom_ppl.py",
            "--selection", str(selection),
            "--source-manifest", str(source_manifest),
            "--inputs", str(inputs),
            "--output", str(tmp_path / "out"),
            "--variable-budgets",
        ],
    )

    ppl_runner.main()
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["protocol"]["variable_budgets"] is True
    assert summary["protocol"]["actual_code_counts"] == {"rule128": 128, "rule3": 3}
    assert summary["state_results"]["unique_0"]["actual_code_counts"] == {"rule128": 128}
    assert summary["state_results"]["unique_1"]["actual_code_counts"] == {"rule3": 3}
    assert (states_seen[0] == 4).all()
    assert (states_seen[1][0, :128] == 5).all()
    assert (states_seen[2][0, :3] == 5).all()
    assert (unpack_weight_codes(model.model.layers[0].proj.qweight) == 4).all()
