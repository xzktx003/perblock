"""Real-model CUDA diagnostic for CIRO two-fold lane normalization and memory.

This runner never changes quantized weights and never selects transports.  It
compares one batch=2 forward/backward against two serial batch=1 passes while
hooking every packed quantized linear to reproduce collector activation
retention.  Only one representative row chunk is materialized for numerical
comparison.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from research_propagation.select_counterfactual_blocks import load_checkpoint


PROTOCOL = "ciro_twofold_cuda_normalization_v1"
SEQLEN = 2048
TARGET_MODULE = "model.layers.0.self_attn.q_proj"
ROW_START = 0
ROW_COUNT = 64
MAX_CUDA_GIB = 70.0
NLL_ABS_TOL = 5e-4
TERM_REL_L2_TOL = 2e-2
ENERGY_REL_L2_TOL = 2e-2
TERM_COSINE_MIN = 0.995
MODEL_FILES = (
    "config.json",
    "quantization_config.json",
    "model.safetensors.index.json",
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
)
EXPECTED_ARCHITECTURE = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 151936,
    "tie_word_embeddings": True,
}
QUANT_MODULE_SUFFIXES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json_no_overwrite(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def model_manifest(model_dir: Path) -> dict[str, str]:
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"model files missing: {missing}")
    return {name: sha256_file(model_dir / name) for name in MODEL_FILES}


def expected_quant_module_names() -> set[str]:
    return {
        f"model.layers.{layer}.{suffix}"
        for layer in range(EXPECTED_ARCHITECTURE["num_hidden_layers"])
        for suffix in QUANT_MODULE_SUFFIXES
    }


def build_packed_qwen3_4b_identity(model_dir: Path) -> dict[str, Any]:
    """Validate architecture plus the complete W3/G128 packed module index.

    Counting stored safetensors elements is invalid for packed integer weights:
    one int32 qweight element encodes several W3 values.  The identity proof
    therefore binds the full file hashes separately and validates the exact
    architecture/quantization metadata and every expected packed module key.
    """

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    architecture = {key: config.get(key) for key in EXPECTED_ARCHITECTURE}
    quantization = json.loads((model_dir / "quantization_config.json").read_text(encoding="utf-8"))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model index has no weight_map")
    expected_packed_keys = {
        f"{module}.{tensor}"
        for module in expected_quant_module_names()
        for tensor in ("qweight", "qzeros", "scales")
    }
    missing = sorted(expected_packed_keys - set(weight_map))
    counts = {
        tensor: sum(name.endswith(f".{tensor}") for name in weight_map)
        for tensor in ("qweight", "qzeros", "scales")
    }
    checks = {
        "architecture_exact": architecture == EXPECTED_ARCHITECTURE,
        "w3": quantization.get("bits") == 3,
        "group_size_128": quantization.get("group_size") == 128,
        "packing_format_auto_gptq": quantization.get("packing_format") == "auto_round:auto_gptq",
        "all_expected_packed_keys_present": not missing,
        "packed_module_counts_exact": counts == {"qweight": 252, "qzeros": 252, "scales": 252},
    }
    return {
        "scheme": "packed_qwen3_4b_architecture_and_complete_module_index",
        "architecture": architecture,
        "quantization": {
            "bits": quantization.get("bits"),
            "group_size": quantization.get("group_size"),
            "quant_method": quantization.get("quant_method"),
            "packing_format": quantization.get("packing_format"),
        },
        "packed_tensor_counts": counts,
        "expected_quant_modules": 252,
        "missing_expected_keys": missing,
        "checks": checks,
        "passed": all(checks.values()),
        "stored_element_count_not_used_as_parameter_count": True,
    }


def expected_hash_gate(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "protocol": Path(args.protocol),
        "runner": Path(__file__),
        "test": Path(args.test_source),
        "loader": Path(load_checkpoint.__code__.co_filename),
    }
    expected = {
        "protocol": args.expected_protocol_sha256,
        "runner": args.expected_runner_sha256,
        "test": args.expected_test_sha256,
        "loader": args.expected_loader_sha256,
    }
    actual = {name: sha256_file(path) for name, path in paths.items()}
    for name in paths:
        if actual[name] != expected[name]:
            raise ValueError(f"{name} sha256 mismatch")
    manifest = model_manifest(Path(args.model_dir))
    manifest_sha = json_sha256(manifest)
    if manifest_sha != args.expected_model_manifest_sha256:
        raise ValueError("model manifest sha256 mismatch")
    input_sha = sha256_file(Path(args.input))
    if input_sha != args.expected_input_sha256:
        raise ValueError("construction input sha256 mismatch")
    return {
        "paths": {name: str(path) for name, path in paths.items()},
        "source_sha256": actual,
        "model_files_sha256": manifest,
        "model_manifest_sha256": manifest_sha,
        "construction_input_sha256": input_sha,
    }


def load_twofold_input(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    ids = tensors["input_ids"] if "input_ids" in tensors else next(iter(tensors.values()))
    ids = ids.long().cpu().contiguous()
    if tuple(ids.shape) != (2, SEQLEN):
        raise ValueError(f"construction input must have exact shape [2,{SEQLEN}]")
    return ids


def per_lane_nll(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or ids.ndim != 2 or logits.shape[:2] != ids.shape:
        raise ValueError("logits/input shape mismatch")
    rows = []
    for lane in range(ids.shape[0]):
        rows.append(
            F.cross_entropy(
                logits[lane, :-1, :].float(),
                ids[lane, 1:].to(logits.device),
                reduction="mean",
            )
        )
    return torch.stack(rows)


def quant_modules(model: torch.nn.Module) -> dict[str, torch.nn.Module]:
    result = {name: module for name, module in model.named_modules() if hasattr(module, "qweight")}
    if not result:
        raise ValueError("model has no packed quantized modules")
    return result


def validate_runtime_quant_modules(modules: Mapping[str, Any]) -> dict[str, Any]:
    expected = expected_quant_module_names()
    actual = set(modules)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected or len(modules) != 252:
        raise ValueError(
            "runtime quant module universe mismatch; "
            f"count={len(modules)}, missing={missing}, unexpected={unexpected}"
        )
    return {
        "expected_count": 252,
        "actual_count": len(modules),
        "names_exact": True,
        "names_sha256": json_sha256(sorted(actual)),
    }


def capture_twofold_state(
    *,
    model: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    input_ids: torch.Tensor,
    device: torch.device,
    target_module: str,
    row_start: int,
    row_count: int,
) -> dict[str, Any]:
    """Run one F/B and return CPU target terms/energies plus coverage."""

    if input_ids.ndim != 2 or input_ids.shape[0] < 1:
        raise ValueError("input_ids must be [B,T] with B>=1")
    if target_module not in modules:
        raise ValueError(f"target module not found: {target_module}")
    if row_start < 0 or row_count <= 0:
        raise ValueError("invalid target row range")
    target = modules[target_module]
    out_features = int(getattr(target, "outfeatures", -1))
    if row_start + row_count > out_features:
        raise ValueError("target row range exceeds module output size")
    visited: list[str] = []
    holders: list[list[torch.Tensor]] = []
    handles = []
    target_terms: torch.Tensor | None = None
    target_energies: torch.Tensor | None = None
    hooks_removed = False
    try:
        for name, module in modules.items():

            def hook_for(module_name: str):
                def hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                    if not isinstance(output, torch.Tensor):
                        raise TypeError("normalization diagnostic only supports Tensor-output quant linears")
                    holder = [inputs[0].detach()]
                    holders.append(holder)
                    if not output.requires_grad:
                        output.requires_grad_(True)

                    def backward(gradient: torch.Tensor):
                        nonlocal target_energies, target_terms
                        activations = holder.pop()
                        visited.append(module_name)
                        if module_name == target_module:
                            grad_chunk = gradient[..., row_start : row_start + row_count].detach()
                            target_terms = torch.einsum(
                                "bto,bti->boi", grad_chunk.float(), activations.float()
                            ).detach().cpu()
                            target_energies = activations.float().square().sum(dim=1).detach().cpu()
                        return gradient

                    output.register_hook(backward)

                return hook

            handles.append(module.register_forward_hook(hook_for(name)))
        ids = input_ids.to(device)
        model.zero_grad(set_to_none=True)
        logits = model(input_ids=ids, use_cache=False).logits
        losses = per_lane_nll(logits, ids)
        losses.sum().backward()
    finally:
        for handle in handles:
            handle.remove()
        hooks_removed = True
        for holder in holders:
            holder.clear()
    counts = Counter(visited)
    missing = sorted(set(modules) - set(counts))
    duplicate = sorted(name for name, count in counts.items() if count != 1)
    if missing or duplicate:
        raise ValueError(f"quant module coverage failure: missing={missing}, duplicate={duplicate}")
    if target_terms is None or target_energies is None:
        raise RuntimeError("target terms/energies were not captured")
    return {
        "per_lane_nll": losses.detach().cpu(),
        "terms": target_terms,
        "energies": target_energies,
        "forward_passes": 1,
        "backward_passes": 1,
        "visited_module_count": len(visited),
        "requested_module_count": len(modules),
        "hooks_removed": hooks_removed,
    }


def _relative_l2(left: torch.Tensor, right: torch.Tensor) -> float:
    denominator = max(float(torch.linalg.vector_norm(right.double())), 1e-12)
    return float(torch.linalg.vector_norm((left - right).double())) / denominator


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left64 = left.double().reshape(-1)
    right64 = right.double().reshape(-1)
    denominator = float(torch.linalg.vector_norm(left64) * torch.linalg.vector_norm(right64))
    if denominator == 0.0:
        return 1.0 if torch.equal(left64, right64) else 0.0
    return float(torch.dot(left64, right64)) / denominator


def compare_batch_and_serial(batch: Mapping[str, Any], serial: list[Mapping[str, Any]]) -> dict[str, Any]:
    if len(serial) != 2:
        raise ValueError("exactly two serial lanes are required")
    serial_nll = torch.stack([item["per_lane_nll"].reshape(()) for item in serial])
    serial_terms = torch.cat([item["terms"] for item in serial], dim=0)
    serial_energies = torch.cat([item["energies"] for item in serial], dim=0)
    batch_nll = batch["per_lane_nll"]
    batch_terms = batch["terms"]
    batch_energies = batch["energies"]
    if batch_nll.shape != serial_nll.shape or batch_terms.shape != serial_terms.shape or batch_energies.shape != serial_energies.shape:
        raise ValueError("batch/serial diagnostic shapes differ")
    per_lane = []
    for lane in range(2):
        per_lane.append(
            {
                "lane": lane,
                "nll_abs_error": abs(float(batch_nll[lane] - serial_nll[lane])),
                "term_relative_l2": _relative_l2(batch_terms[lane], serial_terms[lane]),
                "term_cosine": _cosine(batch_terms[lane], serial_terms[lane]),
                "term_max_abs_error": float((batch_terms[lane] - serial_terms[lane]).abs().max()),
                "energy_relative_l2": _relative_l2(batch_energies[lane], serial_energies[lane]),
                "energy_max_abs_error": float((batch_energies[lane] - serial_energies[lane]).abs().max()),
            }
        )
    checks = {
        "nll_normalized": max(item["nll_abs_error"] for item in per_lane) <= NLL_ABS_TOL,
        "terms_relative_l2": max(item["term_relative_l2"] for item in per_lane) <= TERM_REL_L2_TOL,
        "terms_cosine": min(item["term_cosine"] for item in per_lane) >= TERM_COSINE_MIN,
        "energies_relative_l2": max(item["energy_relative_l2"] for item in per_lane) <= ENERGY_REL_L2_TOL,
        "coverage": all(
            item["visited_module_count"] == item["requested_module_count"] and item["hooks_removed"]
            for item in [batch, *serial]
        ),
        "one_forward_backward_each": all(
            item["forward_passes"] == 1 and item["backward_passes"] == 1 for item in [batch, *serial]
        ),
    }
    return {
        "batch_per_lane_nll": [float(value) for value in batch_nll.tolist()],
        "serial_per_lane_nll": [float(value) for value in serial_nll.tolist()],
        "per_lane_errors": per_lane,
        "tolerances": {
            "nll_abs": NLL_ABS_TOL,
            "term_relative_l2": TERM_REL_L2_TOL,
            "energy_relative_l2": ENERGY_REL_L2_TOL,
            "term_cosine_min": TERM_COSINE_MIN,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def require_physical_gpu2() -> tuple[torch.device, dict[str, Any]]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "2" or torch.cuda.device_count() != 1:
        raise ValueError("diagnostic requires CUDA_VISIBLE_DEVICES=2 and exactly one visible GPU")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    cap_bytes = min(int(MAX_CUDA_GIB * 1024**3), int(properties.total_memory))
    torch.cuda.set_per_process_memory_fraction(cap_bytes / int(properties.total_memory), device)
    return device, {
        "CUDA_VISIBLE_DEVICES": visible,
        "logical_device": "cuda:0",
        "physical_device_required": 2,
        "name": properties.name,
        "total_memory_bytes": int(properties.total_memory),
        "memory_cap_bytes": cap_bytes,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    hashes = expected_hash_gate(args)
    inputs = load_twofold_input(Path(args.input))
    identity = build_packed_qwen3_4b_identity(Path(args.model_dir))
    if not identity["passed"]:
        raise ValueError("model identity failed")
    base = {
        "protocol": PROTOCOL,
        "created_at_utc": utc_now(),
        "status": "preflight_passed" if args.preflight_only else "running",
        "not_scientific_result": True,
        "weights_modified": False,
        "selection_performed": False,
        "audit_accessed": False,
        "input_role": "construction_only",
        "hashes": hashes,
        "model_identity": identity,
        "geometry": {
            "input_shape": list(inputs.shape),
            "target_module": TARGET_MODULE,
            "row_start": ROW_START,
            "row_count": ROW_COUNT,
        },
    }
    if args.preflight_only:
        base["cuda_accessed"] = False
        base["result_sha256"] = json_sha256(base)
        write_json_no_overwrite(output, base)
        return base

    device, cuda = require_physical_gpu2()
    load_started = time.perf_counter()
    loaded = load_checkpoint(
        str(Path(args.model_dir)),
        loader=args.loader,
        dtype=torch.bfloat16,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = quant_modules(model)
    runtime_identity = validate_runtime_quant_modules(modules)
    if TARGET_MODULE not in modules:
        raise ValueError(f"fixed target module absent: {TARGET_MODULE}")
    model_load_seconds = time.perf_counter() - load_started

    passes = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    batch_started = time.perf_counter()
    batch = capture_twofold_state(
        model=model,
        modules=modules,
        input_ids=inputs,
        device=device,
        target_module=TARGET_MODULE,
        row_start=ROW_START,
        row_count=ROW_COUNT,
    )
    torch.cuda.synchronize()
    batch_seconds = time.perf_counter() - batch_started
    batch_peak = int(torch.cuda.max_memory_allocated(device))
    passes.append({"label": "batch2", "wall_seconds": batch_seconds, "peak_allocated_bytes": batch_peak})

    serial = []
    for lane in range(2):
        torch.cuda.reset_peak_memory_stats(device)
        lane_started = time.perf_counter()
        state = capture_twofold_state(
            model=model,
            modules=modules,
            input_ids=inputs[lane : lane + 1],
            device=device,
            target_module=TARGET_MODULE,
            row_start=ROW_START,
            row_count=ROW_COUNT,
        )
        torch.cuda.synchronize()
        passes.append(
            {
                "label": f"serial_lane{lane}",
                "wall_seconds": time.perf_counter() - lane_started,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            }
        )
        serial.append(state)
    comparison = compare_batch_and_serial(batch, serial)
    memory_check = batch_peak <= int(MAX_CUDA_GIB * 1024**3)
    checks = {
        **comparison["checks"],
        "runtime_quant_module_universe_exact": runtime_identity["names_exact"]
        and runtime_identity["actual_count"] == 252,
        "batch2_peak_within_cap": memory_check,
    }
    result = {
        **base,
        "status": "passed" if all(checks.values()) else "failed_gate",
        "cuda_accessed": True,
        "cuda": cuda,
        "loader": args.loader,
        "gptq_backend": args.gptq_backend,
        "quant_module_count": len(modules),
        "runtime_quant_module_identity": runtime_identity,
        "comparison": comparison,
        "memory": {
            "batch2_peak_allocated_bytes": batch_peak,
            "batch2_peak_allocated_gib": batch_peak / 1024**3,
            "cap_gib": MAX_CUDA_GIB,
        },
        "passes": passes,
        "checks": checks,
        "timing_seconds": {
            "model_load": model_load_seconds,
            "diagnostic": sum(float(item["wall_seconds"]) for item in passes),
        },
        "scientific_claim_authorized": False,
    }
    result["result_sha256"] = json_sha256(result)
    write_json_no_overwrite(output, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--test-source", required=True)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-test-sha256", required=True)
    parser.add_argument("--expected-loader-sha256", required=True)
    parser.add_argument("--expected-model-manifest-sha256", required=True)
    parser.add_argument("--expected-input-sha256", required=True)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--preflight-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = run(args)
    except Exception as exc:
        failure = {
            "protocol": PROTOCOL,
            "created_at_utc": utc_now(),
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "not_scientific_result": True,
            "weights_modified": False,
            "selection_performed": False,
            "audit_accessed": False,
        }
        failure_path = Path(args.output).with_name(Path(args.output).stem + ".failure.json")
        if not failure_path.exists():
            write_json_no_overwrite(failure_path, failure)
        raise
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in {"preflight_passed", "passed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
