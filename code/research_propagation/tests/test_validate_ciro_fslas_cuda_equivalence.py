from __future__ import annotations

import json

import pytest
import torch

from research_propagation.validate_ciro_fslas_cuda_equivalence import (
    EXPECTED_ARCHITECTURE,
    MODEL_FILES,
    QUANT_MODULE_SUFFIXES,
    TARGETS,
    QuantCapture,
    TargetMeasurements,
    TargetSpec,
    _module_call_terms,
    _register_quant_capture_hooks,
    build_packed_qwen3_4b_identity,
    collect_fslas_layerwise,
    collect_serial_reference,
    compare_measurements,
    fapo_signature_for_fixed_root,
    parse_target,
    validate_input_manifest,
)


class TinyQuant(torch.nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.eye(features), requires_grad=False)
        self.register_buffer("qweight", torch.zeros(1, dtype=torch.int32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.matmul(self.weight)


class RepeatedQuantLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a = TinyQuant(3)
        self.q_b = TinyQuant(3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.q_a(x)
        x = self.q_b(x)
        return self.q_a(x)


class Output:
    def __init__(self, logits: torch.Tensor | None = None, last_hidden_state: torch.Tensor | None = None):
        self.logits = logits
        self.last_hidden_state = last_hidden_state


class FakeSelfAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = TinyQuant(3)


class FakeDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = FakeSelfAttention()

    def forward(self, hidden_states: torch.Tensor, **_kwargs) -> tuple[torch.Tensor]:
        return (torch.tanh(self.self_attn.q_proj(hidden_states)),)


class FakeBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 3)
        self.layers = torch.nn.ModuleList([FakeDecoderLayer()])
        self.norm = torch.nn.LayerNorm(3)

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False, return_dict: bool = True) -> Output:
        del use_cache, return_dict
        hidden = self.embed_tokens(input_ids)
        position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        for layer in self.layers:
            hidden = layer(hidden, position_ids=position_ids)[0]
        return Output(last_hidden_state=self.norm(hidden))


class FakeCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = FakeBackbone()
        self.lm_head = torch.nn.Linear(3, 8, bias=False)

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        hidden = self.model(input_ids=input_ids, use_cache=use_cache, return_dict=True).last_hidden_state
        assert hidden is not None
        return Output(logits=self.lm_head(hidden))


def write_fake_model_dir(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(EXPECTED_ARCHITECTURE), encoding="utf-8")
    (model_dir / "quantization_config.json").write_text(
        json.dumps({"bits": 3, "group_size": 128, "quant_method": "auto-round", "packing_format": "auto_round:auto_gptq"}),
        encoding="utf-8",
    )
    weight_map = {
        f"model.layers.{layer}.{suffix}.{tensor}": "model-00001-of-00003.safetensors"
        for layer in range(36)
        for suffix in QUANT_MODULE_SUFFIXES
        for tensor in ("qweight", "qzeros", "scales")
    }
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    for name in MODEL_FILES:
        path = model_dir / name
        if not path.exists():
            path.write_bytes(name.encode())
    return model_dir


def test_packed_identity_binds_complete_qwen3_autoround_manifest(tmp_path) -> None:
    model_dir = write_fake_model_dir(tmp_path)
    identity = build_packed_qwen3_4b_identity(model_dir)
    assert identity["passed"] is True
    assert identity["checks"]["all_expected_packed_keys_present"] is True
    assert identity["packed_tensor_counts"] == {"qweight": 252, "qzeros": 252, "scales": 252}

    index_path = model_dir / "model.safetensors.index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    payload["weight_map"].pop("model.layers.35.self_attn.o_proj.qweight")
    index_path.write_text(json.dumps(payload), encoding="utf-8")
    broken = build_packed_qwen3_4b_identity(model_dir)
    assert broken["passed"] is False
    assert broken["checks"]["all_expected_packed_keys_present"] is False


def test_input_manifest_binds_optional_input_file(tmp_path) -> None:
    data = tmp_path / "folds.safetensors"
    data.write_bytes(b"not-real-safetensors-for-preflight")
    import hashlib

    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"seqlen": 2048, "construction": {"path": str(data), "file_sha256": digest}}),
        encoding="utf-8",
    )
    checked = validate_input_manifest(manifest, data)
    assert checked["bound_input_sha256"] == digest

    manifest.write_text(
        json.dumps({"seqlen": 2048, "construction": {"path": str(data), "file_sha256": "bad"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sha256"):
        validate_input_manifest(manifest, data)


def test_quant_capture_preserves_global_forward_order_for_repeated_modules() -> None:
    layer = RepeatedQuantLayer()
    modules = {"q_a": layer.q_a, "q_b": layer.q_b}
    call_store: dict[str, list[QuantCapture]] = {}
    handles, live = _register_quant_capture_hooks(modules=modules, requested=("q_a", "q_b"), call_store=call_store)
    try:
        x = torch.randn(1, 4, 3, requires_grad=True)
        y = layer(x)
        y.sum().backward()
        assert not live
    finally:
        for handle in handles:
            handle.remove()
    ordered = sorted((record for records in call_store.values() for record in records), key=lambda item: item.ordinal)
    assert [(record.module_name, record.call_index) for record in ordered] == [("q_a", 0), ("q_b", 0), ("q_a", 1)]
    measured = _module_call_terms([call_store["q_a"][0]], row_start=0, row_count=2)
    assert measured.terms.shape == (1, 2, 3)
    assert measured.energies.shape == (1, 3)


def test_frozen_fake_full_path_collects_xg_and_keeps_parameter_grads_none() -> None:
    model = FakeCausalLM().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    target = TargetSpec("model.layers.0.self_attn.q_proj", layer_index=0, local_name="self_attn.q_proj", row_start=0, row_count=2)
    modules = {target.name: model.model.layers[0].self_attn.q_proj}
    input_ids = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)

    ref, ref_receipt = collect_serial_reference(
        model=model,
        input_ids=input_ids,
        modules=modules,
        targets=(target,),
        device=torch.device("cpu"),
    )
    fslas, fslas_receipt = collect_fslas_layerwise(
        model=model,
        input_ids=input_ids,
        modules=modules,
        targets=(target,),
        device=torch.device("cpu"),
        checkpoint_atol=1e-6,
        checkpoint_rtol=1e-6,
    )
    comparison = compare_measurements(
        reference=ref,
        fslas=fslas,
        ref_nll=ref_receipt["per_fold_nll"],
        fslas_nll=fslas_receipt["per_fold_nll"],
    )
    assert comparison["passed"] is True
    assert ref[target.name].terms.abs().sum() > 0
    assert len(ref[target.name].calls) == 2
    assert len(fslas[target.name].calls) == 2
    assert ref_receipt["embedding_grad_hook_used"] is True
    assert ref_receipt["embedding_grad_count"] == 2
    assert ref_receipt["parameters_grad_all_none"] is True
    assert fslas_receipt["hidden_chain_released"] is True
    assert fslas_receipt["target_hooks_cleared"] is True
    assert all(parameter.grad is None for parameter in model.parameters())


def test_compare_measurements_enforces_nll_terms_and_energy_thresholds() -> None:
    terms = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[0.5, 1.5], [2.5, 3.5]]])
    energies = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
    ref = {"target": TargetMeasurements(terms=terms, energies=energies, calls=())}
    got = {"target": TargetMeasurements(terms=terms.clone(), energies=energies.clone(), calls=())}
    result = compare_measurements(reference=ref, fslas=got, ref_nll=(1.0, 2.0), fslas_nll=(1.0, 2.0))
    assert result["passed"] is True
    assert all(result["checks"].values())

    bad = {"target": TargetMeasurements(terms=terms * 2.0, energies=energies, calls=())}
    failed = compare_measurements(reference=ref, fslas=bad, ref_nll=(1.0, 2.0), fslas_nll=(1.0, 2.0))
    assert failed["passed"] is False
    assert failed["checks"]["term_relative_l2"] is False


def test_fapo_fixed_root_signature_uses_root_linear_coordinates() -> None:
    call0 = QuantCapture(
        module_name="m",
        call_index=0,
        ordinal=0,
        inputs=torch.tensor([[[0.0, 0.0, 2.0], [1.0, 0.0, 3.0]]]),
        outputs=torch.empty(0),
        output_grads=torch.tensor([[[1.0], [1.0]]]),
    )
    call1 = QuantCapture(
        module_name="m",
        call_index=0,
        ordinal=1,
        inputs=torch.tensor([[[0.0, 0.0, 2.0], [1.0, 0.0, 5.0]]]),
        outputs=torch.empty(0),
        output_grads=torch.tensor([[[1.0], [1.0]]]),
    )
    measurements = TargetMeasurements(
        terms=torch.tensor([[[1.0, 3.0, 5.0]], [[2.0, 4.0, 8.0]]]),
        energies=torch.ones(2, 3),
        calls=(call0, call1),
    )
    root = {
        "id": "r",
        "module": "m",
        "row": 0,
        "receiver_col": 2,
        "supplier_col": 0,
        "delta": 0.5,
        "stable_pair_id": "stable",
    }
    signature = fapo_signature_for_fixed_root(root, measurements)
    assert signature["u_sum_by_fold"] == [2.0, 3.0]
    assert signature["u_t_by_fold"] == [[1.0, 1.0], [1.0, 2.0]]
    assert signature["sign"] == [1, 1]


def test_fixed_targets_parse_to_expected_layers() -> None:
    parsed = [parse_target(name) for name in TARGETS]
    assert [(item.layer_index, item.local_name) for item in parsed] == [
        (0, "self_attn.q_proj"),
        (18, "mlp.down_proj"),
        (35, "self_attn.o_proj"),
    ]
