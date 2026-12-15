#!/usr/bin/env python3
"""CPU-only PCQR-V9.3 real packed identity gate.

This script reads an existing packed AutoRound/GPTQ checkpoint, never loads a
model, never uses CUDA, and never writes checkpoint files.  It validates that
the PCQR CPU slice representation is byte/semantics-identical to the packed
anchor after unpacking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.pareto_code_proximal_refinement import AnchorW3, materialize_w3_slice, tensor_sha256
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta


DEFAULT_MODEL_DIR = Path(
    "code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
)
DEFAULT_MODULES = (
    "model.layers.0.self_attn.q_proj",
    "model.layers.27.self_attn.o_proj",
    "model.layers.35.mlp.down_proj",
)
GROUP_SIZE = 128


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_index(model_dir: Path) -> dict[str, Any]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    with index_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data.get("weight_map"), dict):
        raise ValueError("invalid safetensors index: missing weight_map")
    return data


def module_tensors(model_dir: Path, weight_map: dict[str, str], module: str) -> tuple[dict[str, torch.Tensor], str]:
    names = {suffix: f"{module}.{suffix}" for suffix in ("qweight", "qzeros", "scales")}
    shard = weight_map[names["qweight"]]
    for name in names.values():
        if weight_map.get(name) != shard:
            raise ValueError(f"module tensors for {module} are split across shards")
    tensors = load_file(str(model_dir / shard), device="cpu")
    return {suffix: tensors[name] for suffix, name in names.items()}, shard


def build_anchor(tensors: dict[str, torch.Tensor]) -> tuple[AnchorW3, torch.Tensor, torch.Tensor]:
    qweight = tensors["qweight"]
    scales_packed = tensors["scales"]
    qzeros_packed = tensors["qzeros"]
    codes_in_out = unpack_weight_codes(qweight)
    repacked = pack_weight_codes(codes_in_out)
    zeros_group_out = _unpack_zero_codes(qzeros_packed, bits=3, out_features=scales_packed.shape[1]).long() + 1
    anchor = AnchorW3(
        codes=codes_in_out.contiguous(),
        scales=scales_packed.t().contiguous(),
        qzeros=zeros_group_out.t().contiguous(),
        group_size=GROUP_SIZE,
        qmin=0,
        qmax=7,
        deployment_dtype=torch.bfloat16,
    )
    return anchor, codes_in_out, repacked


def independent_bf16_dequant(anchor: AnchorW3) -> torch.Tensor:
    scale = anchor.scales.repeat_interleave(anchor.group_size, dim=1)
    zero = anchor.qzeros.to(dtype=scale.dtype).repeat_interleave(anchor.group_size, dim=1)
    code = anchor.codes.to(dtype=scale.dtype)
    return (scale * (code - zero)).to(torch.bfloat16).float()


def delta_checks(anchor: AnchorW3, *, max_checks: int = 8) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    base = anchor.materialize_anchor()
    rows = [0, min(anchor.codes.shape[0] - 1, 1), anchor.codes.shape[0] // 2]
    groups = [0, min(anchor.groups - 1, 1), anchor.groups - 1]
    for row in rows:
        for group in groups:
            for local in (0, min(anchor.group_size - 1, 17)):
                col = group * anchor.group_size + local
                code = int(anchor.codes[row, col].item())
                for direction in (-1, 1):
                    if not (anchor.qmin <= code + direction <= anchor.qmax):
                        continue
                    nu = torch.zeros_like(anchor.codes, dtype=torch.float32)
                    sigma = torch.zeros_like(anchor.scales, dtype=torch.float32)
                    nu[row, col] = float(direction)
                    moved = materialize_w3_slice(anchor, nu, sigma)
                    pcqr_delta = float(moved.hard_weight[row, col].item() - base.hard_weight[row, col].item())
                    ref_delta = bf16_code_delta(anchor.scales[row, group], anchor.qzeros[row, group], code, direction)
                    checks.append(
                        {
                            "row": int(row),
                            "group": int(group),
                            "col": int(col),
                            "code": code,
                            "direction": int(direction),
                            "pcqr_delta": pcqr_delta,
                            "reference_delta": ref_delta,
                            "equal": pcqr_delta == ref_delta,
                        }
                    )
                    if len(checks) >= max_checks:
                        return checks
    return checks


def validate_module(model_dir: Path, weight_map: dict[str, str], module: str) -> dict[str, Any]:
    tensors, shard = module_tensors(model_dir, weight_map, module)
    anchor, codes_in_out, repacked = build_anchor(tensors)
    materialized = anchor.materialize_anchor()
    independent = independent_bf16_dequant(anchor)
    deltas = delta_checks(anchor)
    scales_float = anchor.scales.float()
    if not torch.isfinite(scales_float).all() or torch.any(scales_float == 0):
        raise ValueError(f"{module} scales must be finite and nonzero")
    sign_preserved = torch.equal(torch.sign(materialized.scales.float()), torch.sign(anchor.scales.float()))
    return {
        "module": module,
        "shard": shard,
        "qweight_shape": list(tensors["qweight"].shape),
        "qzeros_shape": list(tensors["qzeros"].shape),
        "scales_shape": list(tensors["scales"].shape),
        "qweight_dtype": str(tensors["qweight"].dtype),
        "qzeros_dtype": str(tensors["qzeros"].dtype),
        "scales_dtype": str(tensors["scales"].dtype),
        "codes_shape_pcqr": list(anchor.codes.shape),
        "scales_shape_pcqr": list(anchor.scales.shape),
        "qzeros_shape_pcqr": list(anchor.qzeros.shape),
        "scale_layout": "checkpoint [groups,out] -> pcqr [out,groups]",
        "scales_min": float(scales_float.min().item()),
        "scales_max": float(scales_float.max().item()),
        "scales_negative_count": int((scales_float < 0).sum().item()),
        "scales_positive_count": int((scales_float > 0).sum().item()),
        "scales_zero_count": int((scales_float == 0).sum().item()),
        "scales_finite_nonzero": bool(torch.isfinite(scales_float).all().item() and not torch.any(scales_float == 0)),
        "theta0_scale_signs_preserved": bool(sign_preserved),
        "unpack_repack_qweight_byte_exact": torch.equal(repacked, tensors["qweight"]),
        "theta0_codes_hash_exact": tensor_sha256(materialized.codes) == tensor_sha256(anchor.codes),
        "theta0_scales_hash_exact": tensor_sha256(materialized.scales) == tensor_sha256(anchor.scales),
        "theta0_qzeros_hash_exact": tensor_sha256(materialized.qzeros) == tensor_sha256(anchor.qzeros),
        "hard_weight_independent_bf16_equal": torch.equal(materialized.hard_weight, independent),
        "delta_checks": deltas,
        "delta_checks_all_equal": all(row["equal"] for row in deltas),
        "codes_min": int(anchor.codes.min().item()),
        "codes_max": int(anchor.codes.max().item()),
        "qzeros_min": int(anchor.qzeros.min().item()),
        "qzeros_max": int(anchor.qzeros.max().item()),
    }


def run_gate(model_dir: Path, output_dir: Path, modules: tuple[str, ...] = DEFAULT_MODULES) -> dict[str, Any]:
    index = load_index(model_dir)
    weight_map = {str(k): str(v) for k, v in index["weight_map"].items()}
    required = [f"{module}.{suffix}" for module in modules for suffix in ("qweight", "qzeros", "scales")]
    missing = [name for name in required if name not in weight_map]
    if missing:
        raise KeyError(f"missing required tensors: {missing}")
    script_path = Path(__file__).resolve()
    core_path = script_path.with_name("pareto_code_proximal_refinement.py")
    index_path = model_dir / "model.safetensors.index.json"
    shards = sorted({weight_map[f"{module}.qweight"] for module in modules})
    tracked_paths = [index_path, *[model_dir / shard for shard in shards]]
    pre_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    preflight = {
        "model_dir": str(model_dir),
        "index_path": str(index_path),
        "index_sha256": sha256_file(index_path),
        "script_sha256": sha256_file(script_path),
        "core_sha256": sha256_file(core_path),
        "shards": [{"name": shard, "sha256": sha256_file(model_dir / shard)} for shard in shards],
        "modules": list(modules),
    }
    module_results = [validate_module(model_dir, weight_map, module) for module in modules]
    post_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    if pre_hashes != post_hashes:
        raise RuntimeError("checkpoint hashes changed during read-only gate")
    result = {
        "gate": "pcqr_v93_real_packed_identity",
        "status": "pass" if all(
            row["unpack_repack_qweight_byte_exact"]
            and row["theta0_codes_hash_exact"]
            and row["theta0_scales_hash_exact"]
            and row["theta0_qzeros_hash_exact"]
            and row["scales_finite_nonzero"]
            and row["theta0_scale_signs_preserved"]
            and row["hard_weight_independent_bf16_equal"]
            and row["delta_checks_all_equal"]
            for row in module_results
        ) else "fail",
        "cuda_used": False,
        "model_loaded": False,
        "checkpoint_modified": False,
        "zero_point_rule": "unpack qzeros raw codes then +1",
        "group_size": GROUP_SIZE,
        "preflight": preflight,
        "pre_hashes": pre_hashes,
        "post_hashes": post_hashes,
        "pre_post_hashes_equal": pre_hashes == post_hashes,
        "modules": module_results,
    }
    result["selfhash"] = canonical_json_hash(result)
    output_dir.mkdir(parents=True, exist_ok=False)
    out = output_dir / "result.json"
    with out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_gate(args.model_dir, args.output_dir)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "selfhash": result["selfhash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
