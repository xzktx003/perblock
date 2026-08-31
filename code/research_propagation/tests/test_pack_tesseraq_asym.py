from __future__ import annotations

import json

from safetensors.torch import save_file
import torch
from torch import nn

from auto_round_extension.torch.qlinear_torch import QuantLinear
from research_propagation.audit_packed_qdq import _unpack_gptq
from research_propagation.pack_tesseraq_asym import (
    SafetensorArchive,
    recover_tessera_qparams,
    rectified_sigmoid,
)


def test_rectified_sigmoid_matches_tessera_bounds() -> None:
    values = torch.tensor([-100.0, 0.0, 100.0])
    result = rectified_sigmoid(values)
    torch.testing.assert_close(result, torch.tensor([0.0, 0.5, 1.0]))


def test_least_squares_projection_preserves_codes_and_reduces_drift() -> None:
    generator = torch.Generator().manual_seed(7)
    zeros = torch.tensor([[0.0], [7.0]])
    base_scales = torch.tensor([[0.12], [0.08]])
    factors = torch.tensor([[0.05], [-0.04]])
    effective = base_scales * (2.0 * rectified_sigmoid(factors))
    codes = torch.randint(0, 8, (2, 128), generator=generator).float()
    clean = (codes - zeros) * effective
    serialized = (clean + 0.002 * torch.randn(clean.shape, generator=generator)).to(
        torch.bfloat16
    )

    _, recovered_zeros, projected, diagnostics = recover_tessera_qparams(
        serialized,
        base_scales,
        zeros,
        factors,
        bits=3,
        group_size=128,
        scale_mode="least_squares",
    )

    assert recovered_zeros.flatten().tolist() == [0.0, 7.0]
    assert diagnostics["code_min"] == 0
    assert diagnostics["code_max"] == 7
    assert diagnostics["deployed_qdq_sse"] <= diagnostics["metadata_qdq_sse"]
    assert projected.shape == serialized.shape


def test_native_w3_pack_roundtrip_represents_zero_endpoints() -> None:
    in_features = out_features = 32
    group_size = 32
    zeros = torch.arange(out_features, dtype=torch.float32).remainder(8).reshape(-1, 1)
    scales = torch.linspace(0.02, 0.08, out_features).reshape(-1, 1)
    codes = torch.arange(in_features * out_features).remainder(8).reshape(
        out_features, in_features
    )
    weight = (codes - zeros) * scales
    linear = nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight)

    packed = QuantLinear(3, group_size, in_features, out_features, bias=False)
    packed.pack(linear, scales, zeros, device="cpu")
    unpacked_codes, dequantized = _unpack_gptq(
        packed.qweight,
        packed.qzeros,
        packed.scales,
        bits=3,
        group_size=group_size,
        shape=(out_features, in_features),
        zero_point_offset=0,
    )

    assert unpacked_codes.t().equal(codes.to(torch.int32))
    torch.testing.assert_close(dequantized, weight, atol=7e-5, rtol=2e-3)


def test_safetensor_archive_reads_single_file(tmp_path) -> None:
    tensors = {
        "layer.buf_scales": torch.tensor([1.25]),
        "layer.buf_zeros": torch.tensor([3]),
    }
    save_file(tensors, tmp_path / "model.safetensors")

    with SafetensorArchive(tmp_path) as archive:
        assert archive.keys() == set(tensors)
        assert torch.equal(
            archive.get_tensor("layer.buf_scales"), tensors["layer.buf_scales"]
        )
        assert torch.equal(
            archive.get_tensor("layer.buf_zeros"), tensors["layer.buf_zeros"]
        )


def test_safetensor_archive_reads_hf_shards(tmp_path) -> None:
    first = {"layer0.buf_scales": torch.tensor([0.5])}
    second = {"layer0.buf_zeros": torch.tensor([7])}
    save_file(first, tmp_path / "model-00001-of-00002.safetensors")
    save_file(second, tmp_path / "model-00002-of-00002.safetensors")
    index = {
        "metadata": {"total_size": 16},
        "weight_map": {
            "layer0.buf_scales": "model-00001-of-00002.safetensors",
            "layer0.buf_zeros": "model-00002-of-00002.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )

    with SafetensorArchive(tmp_path) as archive:
        assert archive.keys() == {"layer0.buf_scales", "layer0.buf_zeros"}
        assert torch.equal(
            archive.get_tensor("layer0.buf_scales"), first["layer0.buf_scales"]
        )
        assert torch.equal(
            archive.get_tensor("layer0.buf_zeros"), second["layer0.buf_zeros"]
        )
