#!/usr/bin/env python3
"""Select promising replacement blocks from static source-vs-anchor quantization signatures.

The selector is intentionally outcome-blind: it reads only the floating-point
source checkpoint and an already-packed quantized anchor checkpoint.  It does
not consume candidate checkpoints, heldout losses, task metrics, historical
TCAP rankings, or any generated parent-block quality signal.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import torch

try:  # pragma: no cover - exercised by CLI invocation from repository root.
    from research_propagation.audit_packed_qdq import _unpack_gptq
    from research_propagation.compose_gptq_blocks import TensorStore, _packing_spec
except ModuleNotFoundError:  # pragma: no cover - exercised by direct script invocation.
    from audit_packed_qdq import _unpack_gptq
    from compose_gptq_blocks import TensorStore, _packing_spec


LAYER_RE = re.compile(r"^model\.layers\.(?P<block>\d+)\.(?P<module>.+)\.qweight$")
DEFAULT_MODULE_WEIGHTS = {
    "mlp.down_proj": 1.25,
    "self_attn.o_proj": 1.15,
    "mlp.gate_proj": 1.05,
    "mlp.up_proj": 1.05,
    "self_attn.q_proj": 1.00,
    "self_attn.k_proj": 1.00,
    "self_attn.v_proj": 1.00,
}


@dataclass(frozen=True)
class StaticSignatureConfig:
    """Configuration for outcome-blind static block screening."""

    top_k: int
    depth: int | None
    max_samples_per_tensor: int
    module_weights: dict[str, float]


def _module_key(module: str) -> str:
    """Map a full layer suffix to the quantized linear module key."""

    # Qwen-style names are usually ``self_attn.q_proj`` or ``mlp.down_proj``.
    parts = module.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return module


def _deterministic_sample_indices(length: int, max_samples: int, *, key: str) -> torch.Tensor:
    """Return deterministic systematic sample indices without allocating a permutation."""

    if length <= 0:
        raise ValueError("cannot sample an empty tensor")
    if max_samples <= 0:
        raise ValueError("max_samples_per_tensor must be positive")
    if length <= max_samples:
        return torch.arange(length, dtype=torch.long)
    stride = math.ceil(length / max_samples)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "little") % stride
    indices = offset + stride * torch.arange(max_samples, dtype=torch.long)
    return indices[indices < length]


def _safe_ratio(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    denom = float(denominator.double().sum())
    if denom <= torch.finfo(torch.float64).tiny:
        return 0.0
    return float(numerator.double().sum() / denom)


def _scale_grid(scales: torch.Tensor, *, group_size: int, shape: tuple[int, int]) -> torch.Tensor:
    """Expand GPTQ scales to the dequantized weight layout [out, in]."""

    out_features, in_features = shape
    groups = torch.div(
        torch.arange(in_features, dtype=torch.long), group_size, rounding_mode="floor"
    )
    if int(groups[-1]) >= scales.shape[0] or scales.shape[1] != out_features:
        raise ValueError(
            f"scale shape {tuple(scales.shape)} is incompatible with weight shape {shape} "
            f"and group_size={group_size}"
        )
    return scales[groups].float().t().contiguous()


def _tensor_signature(
    *,
    name: str,
    fp: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    group_size: int,
    zero_point_offset: int,
    max_samples_per_tensor: int,
    module_weight: float,
) -> dict[str, Any]:
    """Compute static, outcome-blind features for one packed linear tensor."""

    if fp.ndim != 2:
        raise ValueError(f"source tensor {name.removesuffix('.qweight') + '.weight'} must be rank 2")
    shape = tuple(int(dim) for dim in fp.shape)
    codes, qdq = _unpack_gptq(
        qweight,
        qzeros,
        scales,
        bits=bits,
        group_size=group_size,
        shape=shape,
        zero_point_offset=zero_point_offset,
    )
    codes_by_weight = codes.t().contiguous()
    scale_by_weight = _scale_grid(scales, group_size=group_size, shape=shape)

    fp_flat = fp.float().flatten()
    qdq_flat = qdq.float().flatten()
    scale_flat = scale_by_weight.flatten().clamp_min(torch.finfo(torch.float32).tiny)
    code_flat = codes_by_weight.flatten()
    indices = _deterministic_sample_indices(
        fp_flat.numel(),
        max_samples_per_tensor,
        key=name,
    )

    fp_sample = fp_flat[indices]
    qdq_sample = qdq_flat[indices]
    scale_sample = scale_flat[indices]
    code_sample = code_flat[indices]
    residual = fp_sample - qdq_sample
    residual_sse = residual.double().square()
    source_sse = fp_sample.double().square()
    residual_energy_ratio = _safe_ratio(residual_sse, source_sse)

    code_max = (1 << bits) - 1
    legal_down = code_sample > 0
    legal_up = code_sample < code_max
    legal_mobility = (legal_down & legal_up).float()
    saturation_rate = float((~(legal_down & legal_up)).float().mean())
    normalized_pressure = (residual.abs() / scale_sample).clamp(max=1.0)
    code_boundary_mobility = float((normalized_pressure * legal_mobility).mean())

    scale_mean = float(scale_sample.mean())
    scale_std = float(scale_sample.std(unbiased=False))
    scale_cv = scale_std / max(scale_mean, torch.finfo(torch.float32).tiny)
    scale_p95 = float(torch.quantile(scale_sample, 0.95))
    scale_tail_ratio = scale_p95 / max(scale_mean, torch.finfo(torch.float32).tiny)
    scale_stress = math.log1p(scale_cv) + 0.10 * math.log1p(scale_tail_ratio)

    # Higher score means "worth spending a real candidate-generation/probing pass".
    # Residual energy supplies need, mobility supplies feasibility, scale stress
    # flags fragile quantizer geometry, saturation penalizes blocked code motion.
    feasibility = 0.65 + 0.35 * code_boundary_mobility
    saturation_penalty = 1.0 - 0.25 * saturation_rate
    score = (
        module_weight
        * residual_energy_ratio
        * feasibility
        * (1.0 + 0.15 * scale_stress)
        * saturation_penalty
    )

    return {
        "name": name.removesuffix(".qweight"),
        "shape": list(shape),
        "elements": int(fp_flat.numel()),
        "sampled_elements": int(indices.numel()),
        "module_weight": float(module_weight),
        "residual_energy_ratio": float(residual_energy_ratio),
        "code_boundary_mobility": float(code_boundary_mobility),
        "saturation_rate": float(saturation_rate),
        "scale_cv": float(scale_cv),
        "scale_tail_ratio": float(scale_tail_ratio),
        "scale_stress": float(scale_stress),
        "static_signature_score": float(score),
    }


def _iter_layer_qweights(anchor_store: TensorStore) -> Iterable[tuple[int, str, str]]:
    for name in sorted(anchor_store.weight_map):
        match = LAYER_RE.match(name)
        if match:
            yield int(match.group("block")), match.group("module"), name


def select_static_quant_delta_signature(
    *,
    source_fp: Path,
    anchor: Path,
    config: StaticSignatureConfig,
) -> dict[str, Any]:
    """Rank blocks by source-vs-anchor quantization-delta signatures."""

    with ExitStack() as stack:
        source_store = TensorStore(source_fp, stack)
        anchor_store = TensorStore(anchor, stack)
        packing = _packing_spec(anchor)
        if packing is None:
            raise ValueError(f"anchor checkpoint has no quantization_config.json: {anchor}")
        if packing.bits != 3:
            raise ValueError(f"static signature selector currently expects W3 anchors, got W{packing.bits}")

        block_scores: dict[int, dict[str, Any]] = {}
        tensor_rows: list[dict[str, Any]] = []
        for block, module, qweight_name in _iter_layer_qweights(anchor_store):
            if config.depth is not None and block >= config.depth:
                continue
            prefix = qweight_name.removesuffix(".qweight")
            fp_name = prefix + ".weight"
            module_key = _module_key(module)
            module_weight = float(config.module_weights.get(module_key, 1.0))
            row = _tensor_signature(
                name=qweight_name,
                fp=source_store.tensor(fp_name),
                qweight=anchor_store.tensor(qweight_name),
                qzeros=anchor_store.tensor(prefix + ".qzeros"),
                scales=anchor_store.tensor(prefix + ".scales"),
                bits=packing.bits,
                group_size=packing.group_size,
                zero_point_offset=packing.zero_point_offset,
                max_samples_per_tensor=config.max_samples_per_tensor,
                module_weight=module_weight,
            )
            row["block"] = block
            row["module"] = module_key
            tensor_rows.append(row)

            accumulator = block_scores.setdefault(
                block,
                {
                    "block": block,
                    "static_signature_score": 0.0,
                    "weighted_elements": 0.0,
                    "tensors": 0,
                    "residual_energy_ratio_sum": 0.0,
                    "code_boundary_mobility_sum": 0.0,
                    "scale_stress_sum": 0.0,
                    "saturation_rate_sum": 0.0,
                },
            )
            elements = float(row["elements"])
            accumulator["static_signature_score"] += float(row["static_signature_score"]) * elements
            accumulator["weighted_elements"] += elements
            accumulator["tensors"] += 1
            accumulator["residual_energy_ratio_sum"] += float(row["residual_energy_ratio"])
            accumulator["code_boundary_mobility_sum"] += float(row["code_boundary_mobility"])
            accumulator["scale_stress_sum"] += float(row["scale_stress"])
            accumulator["saturation_rate_sum"] += float(row["saturation_rate"])

    if not block_scores:
        raise ValueError(f"no layer qweight tensors found in anchor checkpoint: {anchor}")

    block_rows: list[dict[str, Any]] = []
    for row in block_scores.values():
        tensors = int(row["tensors"])
        row["static_signature_score"] = float(
            row["static_signature_score"] / max(float(row["weighted_elements"]), 1.0)
        )
        row["residual_energy_ratio_mean"] = float(row.pop("residual_energy_ratio_sum") / tensors)
        row["code_boundary_mobility_mean"] = float(row.pop("code_boundary_mobility_sum") / tensors)
        row["scale_stress_mean"] = float(row.pop("scale_stress_sum") / tensors)
        row["saturation_rate_mean"] = float(row.pop("saturation_rate_sum") / tensors)
        row["weighted_elements"] = int(row["weighted_elements"])
        block_rows.append(row)

    ranked_blocks = sorted(
        block_rows,
        key=lambda item: (-float(item["static_signature_score"]), int(item["block"])),
    )
    selected_blocks = [int(row["block"]) for row in ranked_blocks[: config.top_k]]
    return {
        "purpose": "train_only_static_quantization_delta_signature_selector",
        "source_fp": str(source_fp.resolve()),
        "anchor": str(anchor.resolve()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "uses_source_fp_weights": True,
            "uses_anchor_packed_qdq": True,
            "uses_candidate_checkpoints": False,
            "uses_heldout_losses": False,
            "uses_task_metrics": False,
            "uses_historical_rankings": False,
            "outcome_blind": True,
        },
        "bits": 3,
        "group_size": packing.group_size,  # type: ignore[possibly-undefined]
        "depth": config.depth,
        "top_k": config.top_k,
        "max_samples_per_tensor": config.max_samples_per_tensor,
        "module_weights": config.module_weights,
        "selected_blocks": selected_blocks,
        "ranked_blocks": ranked_blocks,
        "tensor_signatures": sorted(
            tensor_rows,
            key=lambda item: (
                int(item["block"]),
                str(item["module"]),
                str(item["name"]),
            ),
        ),
    }


def _load_module_weights(value: str | None) -> dict[str, float]:
    weights = dict(DEFAULT_MODULE_WEIGHTS)
    if value:
        raw = json.loads(value)
        if not isinstance(raw, dict):
            raise ValueError("--module-weights-json must decode to an object")
        weights.update({str(key): float(val) for key, val in raw.items()})
    return weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-fp", required=True, type=Path)
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--max-samples-per-tensor", type=int, default=65536)
    parser.add_argument(
        "--module-weights-json",
        default=None,
        help="Optional JSON object overriding module weights, e.g. '{\"mlp.down_proj\":1.3}'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.depth is not None and args.depth <= 0:
        raise ValueError("--depth must be positive when provided")
    result = select_static_quant_delta_signature(
        source_fp=args.source_fp,
        anchor=args.anchor,
        config=StaticSignatureConfig(
            top_k=args.top_k,
            depth=args.depth,
            max_samples_per_tensor=args.max_samples_per_tensor,
            module_weights=_load_module_weights(args.module_weights_json),
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "selected_blocks": result["selected_blocks"],
                "top_score": result["ranked_blocks"][0]["static_signature_score"],
                "provenance": result["provenance"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
