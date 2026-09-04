#!/usr/bin/env python3
"""Check W3 AutoRound packing parity at production Llama linear shapes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from auto_round_extension.torch.qlinear_torch_zp import QuantLinear


SHAPES = {
    "attention": (8192, 8192),
    "kv_projection": (8192, 1024),
    "mlp_up": (8192, 28672),
    "mlp_down": (28672, 8192),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shape", choices=tuple(SHAPES), action="append")
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, default=2)
    return parser.parse_args()


def check_shape(
    name: str,
    in_features: int,
    out_features: int,
    *,
    group_size: int,
    tokens: int,
    device: torch.device,
) -> dict[str, object]:
    if in_features % group_size:
        raise ValueError("in_features must be divisible by group_size")
    generator = torch.Generator(device=device).manual_seed(20260904)
    groups = in_features // group_size

    # AutoRound permits signed learned scales. Construct weights exactly on the
    # W3 grid so any discrepancy is attributable to packing/depacking, not RTN.
    scales = torch.empty(
        (out_features, groups), dtype=torch.float16, device=device
    ).uniform_(-0.08, 0.08, generator=generator)
    floor = torch.full_like(scales, 2e-3)
    signed_floor = torch.where(scales < 0, -floor, floor)
    scales = torch.where(scales.abs() < floor, signed_floor, scales)
    zeros = torch.full(
        (out_features, groups), 4.0, dtype=torch.float16, device=device
    )
    codes = torch.randint(
        0,
        8,
        (out_features, in_features),
        dtype=torch.int8,
        device=device,
        generator=generator,
    )
    expanded_scales = scales.repeat_interleave(group_size, dim=1)
    weight = ((codes.to(torch.float16) - 4.0) * expanded_scales).to(torch.float16)
    del codes, expanded_scales

    linear = torch.nn.Linear(in_features, out_features, bias=False, device=device, dtype=torch.float16)
    linear.weight.data.copy_(weight)
    packed = QuantLinear(3, group_size, in_features, out_features, False)
    packed.pack(linear, scales, zeros, device=device)
    packed.to(device)

    inputs = torch.randn(
        tokens, in_features, dtype=torch.float16, device=device, generator=generator
    )
    with torch.inference_mode():
        expected = torch.nn.functional.linear(inputs, weight)
        actual = packed(inputs)
    diff = (actual.float() - expected.float()).abs()
    denominator = expected.float().norm().clamp_min(1e-12)
    relative_l2 = float(diff.norm() / denominator)
    maximum_absolute = float(diff.max())
    finite = bool(torch.isfinite(actual).all())
    passed = finite and relative_l2 <= 5e-3
    return {
        "shape": name,
        "in_features": in_features,
        "out_features": out_features,
        "group_size": group_size,
        "tokens": tokens,
        "finite": finite,
        "relative_l2_error": relative_l2,
        "maximum_absolute_error": maximum_absolute,
        "passed": passed,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    selected = args.shape or list(SHAPES)
    started = time.time()
    checks = []
    for name in selected:
        in_features, out_features = SHAPES[name]
        checks.append(
            check_shape(
                name,
                in_features,
                out_features,
                group_size=args.group_size,
                tokens=args.tokens,
                device=device,
            )
        )
        torch.cuda.empty_cache()
    result = {
        "purpose": "AutoRound W3 pack/dequant parity at Llama-3-70B linear shapes",
        "device": str(device),
        "dtype": "float16",
        "checks": checks,
        "passed": all(bool(item["passed"]) for item in checks),
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
