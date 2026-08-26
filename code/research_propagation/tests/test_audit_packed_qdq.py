from __future__ import annotations

import sys
from pathlib import Path

import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from audit_packed_qdq import _unpack_gptq  # noqa: E402


def test_unpack_gptq_recovers_codes_and_qdq_weights():
    bits = 2
    pack_factor = 32 // bits
    out_features = pack_factor
    in_features = pack_factor
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)

    codes = torch.arange(in_features * out_features, dtype=torch.int64)
    codes = (codes.reshape(in_features, out_features) % 4).to(torch.int32)
    packed_weight = (
        codes.reshape(1, pack_factor, out_features).to(torch.int64)
        << shifts.reshape(1, pack_factor, 1)
    ).sum(dim=1).to(torch.int32)

    zero_points = torch.full((1, out_features), 2, dtype=torch.int32)
    stored_zeros = zero_points - 1
    packed_zeros = (
        stored_zeros.reshape(1, 1, pack_factor).to(torch.int64)
        << shifts.reshape(1, 1, pack_factor)
    ).sum(dim=-1).to(torch.int32)
    scales = torch.full((1, out_features), 0.25, dtype=torch.float16)

    unpacked, qdq = _unpack_gptq(
        packed_weight,
        packed_zeros,
        scales,
        bits=bits,
        group_size=in_features,
        shape=(out_features, in_features),
    )
    assert torch.equal(unpacked, codes)
    expected = ((codes - zero_points).float() * 0.25).t().contiguous()
    assert torch.equal(qdq, expected)


def _pack_dense_3bit(values: torch.Tensor, *, axis: int) -> torch.Tensor:
    """Slow independent reference packer for 32 values -> 3 int32 words."""

    values = values.to(torch.int64).movedim(axis, 0)
    if values.shape[0] % 32:
        raise ValueError("three-bit reference input must be divisible by 32")
    packed_shape = (values.shape[0] // 32 * 3,) + tuple(values.shape[1:])
    packed = torch.zeros(packed_shape, dtype=torch.int64)
    for index in range(values.shape[0]):
        word = (index * 3) // 32
        offset = (index * 3) % 32
        packed[word] |= values[index] << offset
        if offset > 29:
            packed[word + 1] |= values[index] >> (32 - offset)
    return packed.to(torch.int32)


def test_unpack_gptq_recovers_dense_3bit_boundary_codes():
    bits = 3
    in_features = 64
    out_features = 32
    codes = (
        torch.arange(in_features * out_features, dtype=torch.int32)
        .reshape(in_features, out_features)
        .remainder(8)
    )
    packed_weight = _pack_dense_3bit(codes, axis=0)

    zero_points = (
        torch.arange(out_features, dtype=torch.int32).reshape(1, -1).remainder(6) + 1
    )
    stored_zeros = zero_points - 1
    packed_zeros = _pack_dense_3bit(stored_zeros.t(), axis=0).t().contiguous()
    scales = torch.linspace(0.125, 0.5, out_features, dtype=torch.float16).reshape(1, -1)

    unpacked, qdq = _unpack_gptq(
        packed_weight,
        packed_zeros,
        scales,
        bits=bits,
        group_size=in_features,
        shape=(out_features, in_features),
    )
    assert torch.equal(unpacked, codes)
    expected = ((codes - zero_points).float() * scales.float()).t().contiguous()
    assert torch.equal(qdq, expected)
