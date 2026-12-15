#!/usr/bin/env python3
"""Audit algorithmic and packed average bit width for weight-only LLM quantization."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from safetensors import safe_open


# Standard decoder-only Qwen/Llama blocks and the nested hybrid blocks in
# Qwen3.5.  Qwen3.5 alternates 24 linear-attention blocks with 8 full-attention
# blocks, so the quantizable matrix set is intentionally explicit: state
# tensors such as A_log, dt_bias, q/k norms, and Conv1d kernels remain in the
# residual (unquantized) accounting.
QUANTIZED_WEIGHT = re.compile(
    r"^(?:"
    r"model\.layers\.\d+\.(?:"
    r"self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj"
    r")|"
    r"model\.language_model\.layers\.\d+\.(?:"
    r"self_attn\.(?:q|k|v|o)_proj|"
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"mlp\.(?:gate|up|down)_proj"
    r")"
    r")\.weight$"
)

DTYPE_BITS = {
    "BOOL": 1,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "I64": 64,
    "U64": 64,
    "F64": 64,
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def iter_safetensor_info(model_dir: Path) -> Iterable[TensorInfo]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"invalid safetensors weight map: {index_path}")
        keys_by_file: dict[str, list[str]] = {}
        for name, filename in weight_map.items():
            shard = Path(str(filename))
            if shard.is_absolute() or ".." in shard.parts:
                raise RuntimeError(f"invalid safetensors shard path in {index_path}: {filename}")
            keys_by_file.setdefault(str(shard), []).append(str(name))
        for filename, names in sorted(keys_by_file.items()):
            path = model_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"indexed safetensors shard is missing: {path}")
            with safe_open(path, framework="pt", device="cpu") as handle:
                available = set(handle.keys())
                for name in sorted(names):
                    if name not in available:
                        raise RuntimeError(f"indexed tensor {name} is missing from shard {path}")
                    tensor_slice = handle.get_slice(name)
                    yield TensorInfo(
                        name=name,
                        shape=tuple(int(dim) for dim in tensor_slice.get_shape()),
                        dtype=str(tensor_slice.get_dtype()),
                    )
        return

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors found under {model_dir}")
    seen: set[str] = set()
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in seen:
                    raise RuntimeError(f"duplicate tensor key across shards: {name}")
                seen.add(name)
                tensor_slice = handle.get_slice(name)
                yield TensorInfo(
                    name=name,
                    shape=tuple(int(dim) for dim in tensor_slice.get_shape()),
                    dtype=str(tensor_slice.get_dtype()),
                )


def algorithmic_bit_cost(
    tensors: Iterable[TensorInfo],
    *,
    weight_bits: int,
    group_size: int,
    scale_bits: int,
    zero_bits: int,
    residual_bits: int,
    extra_transform_elements: int = 0,
    transform_bits: int = 16,
) -> dict[str, int | float]:
    if min(weight_bits, group_size, scale_bits, residual_bits) <= 0:
        raise ValueError("bit widths and group size must be positive")
    if zero_bits < 0 or extra_transform_elements < 0 or transform_bits <= 0:
        raise ValueError("zero/transform settings are invalid")

    total_parameters = 0
    quantized_parameters = 0
    group_count = 0
    quantized_matrices = 0
    for tensor in tensors:
        total_parameters += tensor.numel
        if QUANTIZED_WEIGHT.match(tensor.name):
            if len(tensor.shape) != 2:
                raise ValueError(f"quantized weight is not a matrix: {tensor}")
            out_features, in_features = tensor.shape
            quantized_parameters += tensor.numel
            group_count += out_features * math.ceil(in_features / group_size)
            quantized_matrices += 1

    if quantized_parameters == 0:
        raise RuntimeError("no quantized Transformer linear weights were matched")
    unquantized_parameters = total_parameters - quantized_parameters
    code_cost = quantized_parameters * weight_bits
    scale_cost = group_count * scale_bits
    zero_cost = group_count * zero_bits
    residual_cost = unquantized_parameters * residual_bits
    transform_cost = extra_transform_elements * transform_bits
    total_bits = code_cost + scale_cost + zero_cost + residual_cost + transform_cost
    return {
        "total_logical_parameters": total_parameters,
        "quantized_parameters": quantized_parameters,
        "unquantized_parameters": unquantized_parameters,
        "quantized_parameter_fraction": quantized_parameters / total_parameters,
        "quantized_matrices": quantized_matrices,
        "group_count": group_count,
        "code_bits": code_cost,
        "scale_bits": scale_cost,
        "zero_point_bits": zero_cost,
        "residual_parameter_bits": residual_cost,
        "transform_bits": transform_cost,
        "total_bits": total_bits,
        "effective_average_bits": total_bits / total_parameters,
        "theoretical_size_gib": total_bits / 8 / 2**30,
        "compression_vs_bf16": (total_parameters * residual_bits) / total_bits,
    }


def packed_payload_bit_cost(model_dir: Path, logical_parameters: int) -> dict[str, object]:
    payload_bits = 0
    tensor_count = 0
    dtype_breakdown: dict[str, int] = {}
    for tensor in iter_safetensor_info(model_dir):
        if tensor.dtype not in DTYPE_BITS:
            raise ValueError(f"unsupported safetensors dtype: {tensor.dtype}")
        bits = tensor.numel * DTYPE_BITS[tensor.dtype]
        payload_bits += bits
        dtype_breakdown[tensor.dtype] = dtype_breakdown.get(tensor.dtype, 0) + bits
        tensor_count += 1
    return {
        "tensor_count": tensor_count,
        "payload_bits": payload_bits,
        "payload_size_gib": payload_bits / 8 / 2**30,
        "payload_scope": "tensor keys selected by model.safetensors.index.json when present",
        "physical_safetensors_file_bytes": sum(
            path.stat().st_size for path in model_dir.rglob("*.safetensors")
        ),
        "effective_average_bits": payload_bits / logical_parameters,
        "dtype_bit_breakdown": dtype_breakdown,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--scale-bits", type=int, default=16)
    parser.add_argument(
        "--zero-bits",
        type=int,
        default=0,
        help="Stored zero-point bits per group; use 0 for symmetric formats.",
    )
    parser.add_argument("--residual-bits", type=int, default=16)
    parser.add_argument("--extra-transform-elements", type=int, default=0)
    parser.add_argument("--transform-bits", type=int, default=16)
    parser.add_argument("--packed-model", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_tensors = list(iter_safetensor_info(args.reference_model))
    algorithmic = algorithmic_bit_cost(
        reference_tensors,
        weight_bits=args.bits,
        group_size=args.group_size,
        scale_bits=args.scale_bits,
        zero_bits=args.zero_bits,
        residual_bits=args.residual_bits,
        extra_transform_elements=args.extra_transform_elements,
        transform_bits=args.transform_bits,
    )
    payload = {
        "method": args.method,
        "reference_model": str(args.reference_model.resolve()),
        "assumptions": {
            "weight_bits": args.bits,
            "group_size": args.group_size,
            "scale_bits_per_group": args.scale_bits,
            "zero_bits_per_group": args.zero_bits,
            "unquantized_parameter_bits": args.residual_bits,
            "extra_transform_elements": args.extra_transform_elements,
            "transform_element_bits": args.transform_bits,
            "quantized_weight_pattern": QUANTIZED_WEIGHT.pattern,
        },
        "algorithmic": algorithmic,
        "packed_checkpoint": None,
    }
    if args.packed_model is not None:
        payload["packed_checkpoint"] = {
            "path": str(args.packed_model.resolve()),
            **packed_payload_bit_cost(
                args.packed_model, int(algorithmic["total_logical_parameters"])
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
