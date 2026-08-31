#!/usr/bin/env python3
"""Project a LightCompress TesseraQ fake checkpoint into native packed W3."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time
from typing import Any

from safetensors import safe_open
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from auto_round_extension.torch.qlinear_torch import QuantLinear
from research_propagation.audit_packed_qdq import _unpack_gptq


class SafetensorArchive:
    """Read tensors from one safetensors file or a Hugging Face shard index."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._stack = ExitStack()
        self._handles: dict[str, Any] = {}
        self._weight_map: dict[str, str] = {}

    def __enter__(self) -> "SafetensorArchive":
        single = self.model_dir / "model.safetensors"
        index_path = self.model_dir / "model.safetensors.index.json"
        if single.is_file():
            handle = self._stack.enter_context(
                safe_open(single, framework="pt", device="cpu")
            )
            self._handles[single.name] = handle
            self._weight_map = {key: single.name for key in handle.keys()}
            return self
        if not index_path.is_file():
            raise FileNotFoundError(
                "TesseraQ packer requires model.safetensors or "
                "model.safetensors.index.json"
            )
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid or empty weight_map: {index_path}")
        self._weight_map = {str(key): str(value) for key, value in weight_map.items()}
        for shard_name in sorted(set(self._weight_map.values())):
            shard_path = self.model_dir / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"safetensors index references missing shard: {shard_path}"
                )
            self._handles[shard_name] = self._stack.enter_context(
                safe_open(shard_path, framework="pt", device="cpu")
            )
        for key, shard_name in self._weight_map.items():
            if key not in self._handles[shard_name].keys():
                raise ValueError(
                    f"safetensors index maps {key!r} to {shard_name!r}, "
                    "but the tensor is absent"
                )
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stack.__exit__(*exc_info)

    def keys(self) -> set[str]:
        return set(self._weight_map)

    def get_tensor(self, key: str) -> torch.Tensor:
        try:
            shard_name = self._weight_map[key]
        except KeyError as exc:
            raise KeyError(f"tensor not found in safetensors archive: {key}") from exc
        return self._handles[shard_name].get_tensor(key)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fake-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--scale-mode",
        choices=("metadata", "least_squares"),
        default="least_squares",
        help=(
            "metadata uses TesseraQ's serialized effective scale; least_squares "
            "projects that fixed code assignment onto the deployable FP16 scale grid"
        ),
    )
    parser.add_argument("--packing-device", default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--max-shard-size", default="2GB")
    return parser.parse_args()


def rectified_sigmoid(
    value: torch.Tensor,
    *,
    gamma: float = -0.1,
    zeta: float = 1.1,
) -> torch.Tensor:
    """TesseraQ's bounded relaxation used for the output-scale factor."""

    return torch.clamp(torch.sigmoid(value) * (zeta - gamma) + gamma, 0.0, 1.0)


def recover_tessera_qparams(
    weight: torch.Tensor,
    base_scales: torch.Tensor,
    zeros: torch.Tensor,
    output_scale_factor: torch.Tensor | None,
    *,
    bits: int,
    group_size: int,
    scale_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float | int]]:
    """Recover fixed codes and FP16 deploy scales from serialized TesseraQ state.

    The fake checkpoint stores BF16 QDQ weights and BF16 optimization buffers.
    We first recover the discrete codes with the official effective-scale formula.
    With ``least_squares``, those codes remain frozen while each group scale is
    projected in closed form onto the FP16 scale grid used by the packed runtime.
    """

    if bits != 3:
        raise ValueError("the TesseraQ projection currently targets integer W3")
    if scale_mode not in {"metadata", "least_squares"}:
        raise ValueError(f"unsupported scale mode: {scale_mode}")
    if weight.ndim != 2:
        raise ValueError("expected a two-dimensional Linear weight")
    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError(
            f"in_features={in_features} is not divisible by group_size={group_size}"
        )
    groups_per_row = in_features // group_size
    expected_groups = out_features * groups_per_row
    if base_scales.numel() != expected_groups or zeros.numel() != expected_groups:
        raise ValueError(
            "TesseraQ qparam count does not match the Linear weight: "
            f"expected {expected_groups}, got scales={base_scales.numel()} "
            f"zeros={zeros.numel()}"
        )

    weight_groups = weight.detach().float().reshape(expected_groups, group_size)
    base = base_scales.detach().float().reshape(expected_groups, 1)
    zero = zeros.detach().float().reshape(expected_groups, 1)
    if output_scale_factor is None:
        effective = base
    else:
        factor = 2.0 * rectified_sigmoid(
            output_scale_factor.detach().float().reshape(expected_groups, 1)
        )
        effective = base * factor
    if not torch.isfinite(effective).all() or bool((effective <= 0).any()):
        raise ValueError("TesseraQ effective scales must be finite and positive")
    if not torch.equal(zero, zero.round()):
        raise ValueError("TesseraQ zero points must be integral")

    maxq = (1 << bits) - 1
    codes = torch.round(weight_groups / effective + zero)
    code_min = int(codes.min())
    code_max = int(codes.max())
    if code_min < 0 or code_max > maxq:
        raise ValueError(
            f"recovered TesseraQ codes [{code_min}, {code_max}] exceed [0, {maxq}]"
        )

    if scale_mode == "least_squares":
        centered = codes - zero
        denominator = centered.square().sum(dim=1, keepdim=True)
        fitted = (centered * weight_groups).sum(dim=1, keepdim=True) / denominator.clamp_min(1e-12)
        deploy_scale = torch.where(denominator > 0, fitted.abs(), effective)
    else:
        deploy_scale = effective

    # The packed runtime stores group scales in FP16.  Freeze the recovered codes
    # before this cast so scale rounding cannot cause an accidental code change.
    deploy_scale = deploy_scale.to(torch.float16).float().clamp_min(torch.finfo(torch.float16).tiny)
    deploy_weight = (codes - zero) * deploy_scale
    difference = deploy_weight - weight_groups
    metadata_weight = (codes - zero) * effective
    metadata_difference = metadata_weight - weight_groups
    diagnostics: dict[str, float | int] = {
        "out_features": out_features,
        "in_features": in_features,
        "groups": expected_groups,
        "codes": codes.numel(),
        "code_min": code_min,
        "code_max": code_max,
        "zero_min": int(zero.min()),
        "zero_max": int(zero.max()),
        "metadata_qdq_sse": float(metadata_difference.double().square().sum()),
        "deployed_qdq_sse": float(difference.double().square().sum()),
        "deployed_qdq_max_abs": float(difference.abs().max()),
    }
    return (
        deploy_scale.reshape(out_features, groups_per_row),
        zero.reshape(out_features, groups_per_row),
        deploy_weight.reshape_as(weight),
        diagnostics,
    )


def _resolve_module(root: nn.Module, name: str) -> nn.Module:
    module: nn.Module = root
    for component in name.split("."):
        module = getattr(module, component)
    return module


def _replace_module(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parent_name, _, child_name = name.rpartition(".")
    parent = _resolve_module(root, parent_name) if parent_name else root
    setattr(parent, child_name, replacement)


def _quantization_config(bits: int, group_size: int, scale_mode: str) -> dict[str, Any]:
    del scale_mode  # Recorded in packing_provenance.json, not the runtime schema.
    return {
        "bits": bits,
        "data_type": "int",
        "group_size": group_size,
        "sym": False,
        "act_bits": 16,
        "quant_method": "auto-round",
        # Native AutoRound stores zero points verbatim.  GPTQ-v1's zero-1
        # convention cannot represent the zero=0 groups present in TesseraQ.
        "packing_format": "auto_round",
    }


@torch.inference_mode()
def pack_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    if args.bits != 3:
        raise ValueError("repository strong-anchor protocol currently requires W3")
    if args.group_size != 128:
        raise ValueError("repository strong-anchor protocol currently requires group size 128")
    fake_root = Path(args.fake_checkpoint)
    output_root = Path(args.output_dir)
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_root}")
    dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]
    packing_device = torch.device(args.packing_device)
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        fake_root,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(fake_root)
    model.eval()

    layers: list[dict[str, Any]] = []
    total_codes = 0
    total_groups = 0
    total_metadata_sse = 0.0
    total_deployed_sse = 0.0
    global_max_abs = 0.0
    with SafetensorArchive(fake_root) as archive:
        archive_keys = archive.keys()
        prefixes = sorted(
            key.removesuffix(".buf_scales")
            for key in archive_keys
            if key.endswith(".buf_scales")
        )
        if not prefixes:
            raise RuntimeError("checkpoint contains no TesseraQ buf_scales tensors")

        for ordinal, prefix in enumerate(prefixes, start=1):
            module = _resolve_module(model, prefix)
            if not isinstance(module, nn.Linear):
                raise TypeError(f"expected nn.Linear at {prefix}, found {type(module).__name__}")
            factor_key = prefix + ".buf_output_scale_factor"
            factor = archive.get_tensor(factor_key) if factor_key in archive_keys else None
            scales, zeros, deploy_weight, diagnostics = recover_tessera_qparams(
                module.weight,
                archive.get_tensor(prefix + ".buf_scales"),
                archive.get_tensor(prefix + ".buf_zeros"),
                factor,
                bits=args.bits,
                group_size=args.group_size,
                scale_mode=args.scale_mode,
            )
            # Feed the exact projected QDQ point to the packer so it cannot
            # reinterpret a BF16 fake weight on a neighboring code boundary.
            module.weight.data.copy_(deploy_weight.to(module.weight.dtype))
            packed = QuantLinear(
                args.bits,
                args.group_size,
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                weight_dtype=module.weight.dtype,
            )
            packed.to("cpu")
            packed.pack(module, scales, zeros, device=packing_device)
            packed.to("cpu")

            _, roundtrip = _unpack_gptq(
                packed.qweight,
                packed.qzeros,
                packed.scales,
                bits=args.bits,
                group_size=args.group_size,
                shape=(module.out_features, module.in_features),
                zero_point_offset=0,
            )
            expected = deploy_weight.float()
            roundtrip_error = roundtrip - expected
            roundtrip_max = float(roundtrip_error.abs().max())
            if roundtrip_max > 1e-6:
                raise RuntimeError(
                    f"packed round trip changed projected weights at {prefix}: {roundtrip_max}"
                )
            diagnostics.update(
                {
                    "name": prefix,
                    "packed_roundtrip_max_abs": roundtrip_max,
                    "ordinal": ordinal,
                }
            )
            layers.append(diagnostics)
            total_codes += int(diagnostics["codes"])
            total_groups += int(diagnostics["groups"])
            total_metadata_sse += float(diagnostics["metadata_qdq_sse"])
            total_deployed_sse += float(diagnostics["deployed_qdq_sse"])
            global_max_abs = max(global_max_abs, float(diagnostics["deployed_qdq_max_abs"]))
            _replace_module(model, prefix, packed)
            del module, scales, zeros, deploy_weight, roundtrip, expected, roundtrip_error
            if packing_device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"packed {ordinal}/{len(prefixes)}: {prefix}", flush=True)

    qconfig = _quantization_config(args.bits, args.group_size, args.scale_mode)
    model.config.quantization_config = qconfig
    model.config.use_cache = False
    output_root.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(
        output_root,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    tokenizer.save_pretrained(output_root)
    (output_root / "quantization_config.json").write_text(
        json.dumps(qconfig, indent=2) + "\n",
        encoding="utf-8",
    )
    result: dict[str, Any] = {
        "source_checkpoint": str(fake_root.resolve()),
        "output_checkpoint": str(output_root.resolve()),
        "bits": args.bits,
        "group_size": args.group_size,
        "sym": False,
        "packing_format": "auto_round",
        "scale_mode": args.scale_mode,
        "quantized_linears": len(layers),
        "total_codes": total_codes,
        "total_groups": total_groups,
        "metadata_qdq_sse": total_metadata_sse,
        "deployed_qdq_sse": total_deployed_sse,
        "deployed_vs_metadata_sse_ratio": total_deployed_sse
        / max(total_metadata_sse, torch.finfo(torch.float64).tiny),
        "deployed_qdq_max_abs": global_max_abs,
        "trainable_parameters": 0,
        "extra_inference_parameters": 0,
        "elapsed_seconds": time.time() - started,
        "layers": layers,
    }
    (output_root / "packing_provenance.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    args = parse_args()
    result = pack_checkpoint(args)
    print(json.dumps({key: value for key, value in result.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
