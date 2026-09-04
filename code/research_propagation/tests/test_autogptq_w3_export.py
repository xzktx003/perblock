from __future__ import annotations

import torch

from auto_round.export.utils import get_autogptq_packing_qlinear
from auto_round_extension.torch.qlinear_torch_zp import QuantLinear


def test_w3_autogptq_export_uses_gptq_v1_reference_packer() -> None:
    assert get_autogptq_packing_qlinear("auto_gptq:cuda", bits=3) is QuantLinear


def test_w3_reference_packer_round_trips_grouped_weights() -> None:
    in_features, out_features, group_size = 256, 64, 128
    generator = torch.Generator().manual_seed(7)
    scales = torch.empty(out_features, 2).uniform_(-0.08, 0.08, generator=generator)
    scales = torch.where(scales.abs() < 0.002, torch.full_like(scales, 0.002), scales)
    zeros = torch.full((out_features, 2), 4.0)
    codes = torch.randint(0, 8, (out_features, in_features), generator=generator)
    weight = (codes - 4).float() * scales.repeat_interleave(group_size, dim=1)
    linear = torch.nn.Linear(in_features, out_features, bias=False)
    linear.weight.data.copy_(weight)

    packed = QuantLinear(3, group_size, in_features, out_features, False, g_idx=True)
    packed.pack(linear, scales, zeros, device="cpu")
    inputs = torch.randn(3, in_features, generator=generator)

    torch.testing.assert_close(packed(inputs), linear(inputs), rtol=1e-3, atol=1e-3)
    assert hasattr(packed, "g_idx")
