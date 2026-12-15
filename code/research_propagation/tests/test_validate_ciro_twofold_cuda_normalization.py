from __future__ import annotations

import json

import pytest
import torch

from research_propagation.validate_ciro_twofold_cuda_normalization import (
    EXPECTED_ARCHITECTURE,
    QUANT_MODULE_SUFFIXES,
    build_packed_qwen3_4b_identity,
    capture_twofold_state,
    compare_batch_and_serial,
    per_lane_nll,
    quant_modules,
    expected_quant_module_names,
    validate_runtime_quant_modules,
)


class Output:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class FakePackedLinear(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.infeatures = in_features
        self.outfeatures = out_features
        self.register_buffer("qweight", torch.zeros(1, dtype=torch.int32))
        weight = torch.arange(in_features * out_features, dtype=torch.float32).reshape(in_features, out_features)
        self.register_buffer("weight", torch.sin(weight / 11.0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.matmul(self.weight)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = FakePackedLinear(5, 6)
        self.second = FakePackedLinear(6, 4)
        self.register_buffer("embedding", torch.cos(torch.arange(35, dtype=torch.float32).reshape(7, 5) / 9.0))
        self.register_buffer("head", torch.sin(torch.arange(28, dtype=torch.float32).reshape(4, 7) / 13.0))

    def forward(self, *, input_ids: torch.Tensor, use_cache: bool = False) -> Output:
        del use_cache
        hidden = self.embedding[input_ids]
        hidden = torch.tanh(self.first(hidden))
        return Output(self.second(hidden).matmul(self.head))


def test_per_lane_nll_and_real_capture_match_two_serial_lanes() -> None:
    model = FakeModel().eval()
    modules = quant_modules(model)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.long)
    batch = capture_twofold_state(
        model=model,
        modules=modules,
        input_ids=ids,
        device=torch.device("cpu"),
        target_module="first",
        row_start=1,
        row_count=3,
    )
    serial = [
        capture_twofold_state(
            model=model,
            modules=modules,
            input_ids=ids[lane : lane + 1],
            device=torch.device("cpu"),
            target_module="first",
            row_start=1,
            row_count=3,
        )
        for lane in range(2)
    ]
    result = compare_batch_and_serial(batch, serial)
    assert result["passed"] is True
    assert all(result["checks"].values())
    assert batch["terms"].shape == (2, 3, 5)
    assert batch["energies"].shape == (2, 5)
    assert batch["visited_module_count"] == batch["requested_module_count"] == 2
    assert batch["hooks_removed"] is True


def test_batch_objective_preserves_lane_means() -> None:
    generator = torch.Generator().manual_seed(12)
    logits = torch.randn(2, 5, 9, generator=generator, requires_grad=True)
    ids = torch.tensor([[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]], dtype=torch.long)
    losses = per_lane_nll(logits, ids)
    serial = torch.stack([per_lane_nll(logits[lane : lane + 1], ids[lane : lane + 1])[0] for lane in range(2)])
    assert losses.shape == (2,)
    assert torch.allclose(losses, serial)


def test_capture_rejects_missing_and_duplicate_quant_module_execution() -> None:
    model = FakeModel().eval()
    unused = FakePackedLinear(5, 6)
    modules = {**quant_modules(model), "unused": unused}
    ids = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    with pytest.raises(ValueError, match=r"missing=\['unused'\]"):
        capture_twofold_state(
            model=model,
            modules=modules,
            input_ids=ids,
            device=torch.device("cpu"),
            target_module="first",
            row_start=0,
            row_count=1,
        )
    assert len(model.first._forward_hooks) == 0
    assert len(unused._forward_hooks) == 0

    original_forward = model.forward

    def duplicate_forward(*, input_ids, use_cache=False):
        result = original_forward(input_ids=input_ids, use_cache=use_cache)
        hidden = model.embedding[input_ids]
        duplicate = model.second(torch.tanh(model.first(hidden))).matmul(model.head)
        return Output(result.logits + duplicate)

    model.forward = duplicate_forward
    with pytest.raises(ValueError, match="duplicate="):
        capture_twofold_state(
            model=model,
            modules=quant_modules(model),
            input_ids=ids,
            device=torch.device("cpu"),
            target_module="first",
            row_start=0,
            row_count=1,
        )


def test_capture_validates_target_geometry() -> None:
    model = FakeModel().eval()
    modules = quant_modules(model)
    ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
    with pytest.raises(ValueError, match="target module not found"):
        capture_twofold_state(
            model=model,
            modules=modules,
            input_ids=ids,
            device=torch.device("cpu"),
            target_module="missing",
            row_start=0,
            row_count=1,
        )
    with pytest.raises(ValueError, match="exceeds"):
        capture_twofold_state(
            model=model,
            modules=modules,
            input_ids=ids,
            device=torch.device("cpu"),
            target_module="first",
            row_start=5,
            row_count=2,
        )


def test_packed_identity_uses_architecture_and_complete_module_index(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps(EXPECTED_ARCHITECTURE), encoding="utf-8")
    (tmp_path / "quantization_config.json").write_text(
        json.dumps({"bits": 3, "group_size": 128, "quant_method": "auto-round", "packing_format": "auto_round:auto_gptq"}),
        encoding="utf-8",
    )
    keys = {
        f"model.layers.{layer}.{suffix}.{tensor}": "shard.safetensors"
        for layer in range(36)
        for suffix in QUANT_MODULE_SUFFIXES
        for tensor in ("qweight", "qzeros", "scales")
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}), encoding="utf-8")
    identity = build_packed_qwen3_4b_identity(tmp_path)
    assert identity["passed"] is True
    assert identity["stored_element_count_not_used_as_parameter_count"] is True
    assert identity["packed_tensor_counts"] == {"qweight": 252, "qzeros": 252, "scales": 252}

    keys.pop("model.layers.35.mlp.down_proj.qweight")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}), encoding="utf-8")
    missing = build_packed_qwen3_4b_identity(tmp_path)
    assert missing["passed"] is False
    assert missing["checks"]["all_expected_packed_keys_present"] is False


def test_runtime_quant_module_universe_must_match_all_252_names() -> None:
    expected = {name: object() for name in expected_quant_module_names()}
    receipt = validate_runtime_quant_modules(expected)
    assert receipt["actual_count"] == receipt["expected_count"] == 252
    assert receipt["names_exact"] is True

    incomplete = dict(expected)
    incomplete.pop("model.layers.35.mlp.down_proj")
    with pytest.raises(ValueError, match="count=251"):
        validate_runtime_quant_modules(incomplete)

    unexpected = dict(expected)
    unexpected["model.layers.36.mlp.down_proj"] = object()
    with pytest.raises(ValueError, match="unexpected"):
        validate_runtime_quant_modules(unexpected)
