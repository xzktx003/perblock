from __future__ import annotations

import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn

from auto_round_extension.torch.qlinear_torch_zp import QuantLinear
from research_propagation.tcap_synth_export import (
    materialize_patched_anchor,
    pack_wrapped_block_tensors,
)


class _FakeOrigLayer(nn.Module):
    def __init__(self, weight: torch.Tensor, *, sym: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.bias = None
        self.bits = 3
        self.group_size = 128
        self.sym = sym


class _FakeWrapper(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor | int,
        *,
        sym: bool = False,
    ) -> None:
        super().__init__()
        self.orig_layer = _FakeOrigLayer(weight, sym=sym)
        self.params = {"value": torch.zeros_like(weight)}
        self.min_scale = torch.ones(1)
        self.max_scale = torch.ones(1)
        self._weight = weight.clone()
        self._scales = scales.clone()
        self._zeros = zeros.clone() if isinstance(zeros, torch.Tensor) else zeros

    def _qdq_weight(
        self,
        value: torch.Tensor,
        min_scale: torch.Tensor,
        max_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | int]:
        assert value.shape == self._weight.shape
        min_scale.add_(17.0)
        max_scale.mul_(3.0)
        zero = self._zeros.clone() if isinstance(self._zeros, torch.Tensor) else self._zeros
        return self._weight.clone(), self._scales.clone(), zero


class _FakeBlock(nn.Module):
    def __init__(self, wrapper: nn.Module) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = wrapper


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_indexed_tensor(root: Path, key: str) -> torch.Tensor:
    index = json.loads((root / "model.safetensors.index.json").read_text())
    with safe_open(root / index["weight_map"][key], framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def test_pack_wrapped_block_tensors_uses_w3_reference_packer_forward_equivalence() -> None:
    generator = torch.Generator().manual_seed(123)
    in_features, out_features, group_size = 256, 64, 128
    scales = torch.empty(out_features, 2).uniform_(0.015, 0.09, generator=generator)
    zeros = torch.randint(1, 7, (out_features, 2), generator=generator).float()
    codes = torch.randint(0, 8, (out_features, in_features), generator=generator).float()
    weight = (codes - zeros.repeat_interleave(group_size, dim=1)) * scales.repeat_interleave(group_size, dim=1)
    wrapper = _FakeWrapper(weight, scales, zeros)
    block = _FakeBlock(wrapper)
    min_before = wrapper.min_scale.clone()
    max_before = wrapper.max_scale.clone()

    packed_tensors = pack_wrapped_block_tensors(block, 5)

    prefix = "model.layers.5.self_attn.q_proj"
    assert sorted(packed_tensors) == [
        f"{prefix}.qweight",
        f"{prefix}.qzeros",
        f"{prefix}.scales",
    ]
    torch.testing.assert_close(wrapper.min_scale, min_before)
    torch.testing.assert_close(wrapper.max_scale, max_before)

    packed = QuantLinear(3, group_size, in_features, out_features, bias=False, g_idx=True)
    packed.qweight = packed_tensors[f"{prefix}.qweight"]
    packed.qzeros = packed_tensors[f"{prefix}.qzeros"]
    packed.scales = packed_tensors[f"{prefix}.scales"]
    linear = nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight)
    inputs = torch.randn(4, in_features, generator=generator)

    torch.testing.assert_close(packed(inputs), linear(inputs), rtol=3e-3, atol=3e-3)


def test_pack_accepts_real_symmetric_autoround_scale_layout() -> None:
    generator = torch.Generator().manual_seed(456)
    in_features, out_features, group_size = 256, 64, 128
    scales = torch.empty(out_features, 2).uniform_(0.015, 0.09, generator=generator)
    codes = torch.randint(0, 8, (out_features, in_features), generator=generator).float()
    weight = (codes - 4) * scales.repeat_interleave(group_size, dim=1)
    wrapper = _FakeWrapper(weight, scales.reshape(-1, 1), 4, sym=True)
    packed_tensors = pack_wrapped_block_tensors(_FakeBlock(wrapper), 9)

    prefix = "model.layers.9.self_attn.q_proj"
    packed = QuantLinear(3, group_size, in_features, out_features, bias=False, g_idx=True)
    packed.qweight = packed_tensors[f"{prefix}.qweight"]
    packed.qzeros = packed_tensors[f"{prefix}.qzeros"]
    packed.scales = packed_tensors[f"{prefix}.scales"]
    linear = nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight)
    inputs = torch.randn(4, in_features, generator=generator)

    assert packed.scales.shape == (2, out_features)
    torch.testing.assert_close(packed(inputs), linear(inputs), rtol=3e-3, atol=3e-3)


def test_materialize_patched_anchor_writes_private_index_without_mutating_anchor(tmp_path: Path) -> None:
    anchor = tmp_path / "anchor"
    output = tmp_path / "patched"
    anchor.mkdir()
    first = {
        "model.layers.5.self_attn.q_proj.qweight": torch.zeros((24, 64), dtype=torch.int32),
        "model.layers.5.self_attn.q_proj.qzeros": torch.zeros((2, 6), dtype=torch.int32),
        "model.layers.5.self_attn.q_proj.scales": torch.ones((2, 64), dtype=torch.float16),
    }
    second = {
        "model.layers.6.self_attn.q_proj.qweight": torch.full((24, 64), 9, dtype=torch.int32),
        "lm_head.weight": torch.arange(8, dtype=torch.float16).reshape(2, 4),
    }
    save_file(first, anchor / "model-00001-of-00002.safetensors", metadata={"format": "pt"})
    save_file(second, anchor / "model-00002-of-00002.safetensors", metadata={"format": "pt"})
    index = {
        "metadata": {"total_size": 123},
        "weight_map": {
            **{key: "model-00001-of-00002.safetensors" for key in first},
            **{key: "model-00002-of-00002.safetensors" for key in second},
        },
    }
    (anchor / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    (anchor / "config.json").write_text('{"model_type": "tiny"}\n')
    source_hashes = {path.name: _sha256(path) for path in anchor.iterdir() if path.is_file()}

    patch = {
        "model.layers.5.self_attn.q_proj.qweight": torch.full((24, 64), 3, dtype=torch.int32),
        "model.layers.5.self_attn.q_proj.scales": torch.full((2, 64), 0.5, dtype=torch.float16),
    }
    manifest = materialize_patched_anchor(anchor, output, patch)

    assert manifest["replaced_tensors"] == 2
    assert manifest["patch_shard"] == "model-tcap-synth-patch.safetensors"
    assert {path.name: _sha256(path) for path in anchor.iterdir() if path.is_file()} == source_hashes

    output_index = json.loads((output / "model.safetensors.index.json").read_text())
    assert output_index["weight_map"]["model.layers.5.self_attn.q_proj.qweight"] == "model-tcap-synth-patch.safetensors"
    assert output_index["weight_map"]["model.layers.5.self_attn.q_proj.scales"] == "model-tcap-synth-patch.safetensors"
    assert output_index["weight_map"]["model.layers.5.self_attn.q_proj.qzeros"] == "model-00001-of-00002.safetensors"
    assert output_index["weight_map"]["lm_head.weight"] == "model-00002-of-00002.safetensors"

    torch.testing.assert_close(
        _read_indexed_tensor(output, "model.layers.5.self_attn.q_proj.qweight"),
        patch["model.layers.5.self_attn.q_proj.qweight"],
    )
    torch.testing.assert_close(
        _read_indexed_tensor(output, "model.layers.5.self_attn.q_proj.qzeros"),
        first["model.layers.5.self_attn.q_proj.qzeros"],
    )
    torch.testing.assert_close(
        _read_indexed_tensor(output, "lm_head.weight"),
        second["lm_head.weight"],
    )


def test_materialize_patched_anchor_supports_empty_null_arm(tmp_path: Path) -> None:
    anchor = tmp_path / "anchor"
    output = tmp_path / "null-arm"
    anchor.mkdir()
    weights = {"model.layers.0.self_attn.q_proj.qweight": torch.zeros((24, 64), dtype=torch.int32)}
    save_file(weights, anchor / "model.safetensors", metadata={"format": "pt"})
    (anchor / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.layers.0.self_attn.q_proj.qweight": "model.safetensors"
                },
            }
        )
    )
    (anchor / "config.json").write_text('{"model_type": "tiny"}\n')

    manifest = materialize_patched_anchor(anchor, output, {})

    assert manifest["replaced_tensors"] == 0
    assert manifest["replaced_payload_bytes"] == 0
    assert (output / manifest["patch_shard"]).is_file()
    with safe_open(output / "model-tcap-synth-patch.safetensors", framework="pt", device="cpu") as handle:
        assert list(handle.keys()) == []
    torch.testing.assert_close(
        _read_indexed_tensor(output, "model.layers.0.self_attn.q_proj.qweight"),
        weights["model.layers.0.self_attn.q_proj.qweight"],
    )
