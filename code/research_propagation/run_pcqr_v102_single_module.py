#!/usr/bin/env python3
"""PCQR-V10.2 single-module transaction runner.

The default ``--preflight-only`` path is deliberately CPU-only: it validates the
frozen files, hashes, tensor layouts, target module tensors, exclusive output
directory, and source code fingerprints without importing/initializing CUDA or
loading a full model.  The CUDA transaction path is a pre-registered one-module
runner for ``model.layers.28.self_attn.o_proj``; it must be launched with exactly
``CUDA_VISIBLE_DEVICES=2`` and never writes a checkpoint or patch.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.pareto_code_proximal_refinement import (
    AnchorW3,
    RadiusPolicy,
    SliceState,
    TrustRegionLimits,
    build_pcqr_v102_pipeline_trial,
    materialize_w3_slice_from_storage,
    run_transactional_round,
    tensor_sha256,
)


RUNNER_VERSION = "pcqr_v102_single_module_runner_v3"
TARGET_MODULE = "model.layers.28.self_attn.o_proj"
TARGET_DEVICE_PHYSICAL = "2"
ANCHOR_MODEL_DIR = Path("code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model")
FP_MODEL_DIR = Path("/data01/datasets/Qwen3-4B-Instruct-2507")
MANIFEST_PATH = Path(
    "code/research_propagation/results/pex_aqct_inputs_qwen3_4b_20260914-224300/pex_aqct_segments_manifest.json"
)
EXPECTED_CONSTRUCTION_FILE_SHA256 = "d7ad07edce5ec92d859299922e3a34ab1d6128a2cb022e830308b69edb55e6fa"
EXPECTED_CONSTRUCTION_TENSOR_SHA256 = "9ffbb9a5f6923dfc9503b592eccce3dc07eff2b81fe85624ee1a77bcc2676523"
EXPECTED_CONSTRUCTION_SHAPE = [3, 2048]
GROUP_SIZE = 128
BITS = 3


@dataclasses.dataclass(frozen=True)
class RunnerConfig:
    anchor_model_dir: Path = ANCHOR_MODEL_DIR
    fp_model_dir: Path = FP_MODEL_DIR
    manifest_path: Path = MANIFEST_PATH
    target_module: str = TARGET_MODULE
    physical_gpu: str = TARGET_DEVICE_PHYSICAL
    max_code_flips: int = 512
    max_flip_fraction: float = 5e-5
    max_scale_groups: int = 32
    max_scale_fraction: float = 4e-4
    scale_alpha: float = 1.0
    initial_trust_radius: float = 1.0
    max_abs_log_scale_step: float = 1e-3
    damping: float = 1e-6
    abs_norm_eps: float = 1e-12
    rel_norm_eps: float = 0.0
    step_response_ratio: float = 0.01
    anchor_response_ratio: float = 0.01
    step_code_flip_ratio: float = 5e-5
    anchor_code_flip_ratio: float = 5e-5
    nll_tolerance: float = 1e-4
    rho_accept: float = 0.25
    rho_high: float = 0.75
    min_pred_magnitude: float = 1e-7
    bias_atol: float = 1e-6
    bias_rtol: float = 1e-6
    kernel_audit_atol: float = 2e-2
    kernel_audit_rtol: float = 2e-2

    def __post_init__(self) -> None:
        finite_fields = (
            "max_flip_fraction",
            "max_scale_fraction",
            "scale_alpha",
            "initial_trust_radius",
            "max_abs_log_scale_step",
            "damping",
            "abs_norm_eps",
            "rel_norm_eps",
            "step_response_ratio",
            "anchor_response_ratio",
            "step_code_flip_ratio",
            "anchor_code_flip_ratio",
            "nll_tolerance",
            "rho_accept",
            "rho_high",
            "min_pred_magnitude",
            "bias_atol",
            "bias_rtol",
            "kernel_audit_atol",
            "kernel_audit_rtol",
        )
        for field in finite_fields:
            value = float(getattr(self, field))
            if not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        if self.max_code_flips < 0 or self.max_scale_groups < 0:
            raise ValueError("code and scale budgets must be non-negative")
        if not (0 <= self.max_flip_fraction <= 1) or not (0 <= self.max_scale_fraction <= 1):
            raise ValueError("code and scale fractions must be in [0, 1]")
        if self.max_abs_log_scale_step < 0:
            raise ValueError("scale drift limits must be non-negative")
        if self.abs_norm_eps <= 0 or self.rel_norm_eps < 0:
            raise ValueError("norm eps values must satisfy abs>0 and rel>=0")
        if not (0 <= self.rho_accept <= self.rho_high):
            raise ValueError("rho thresholds must satisfy 0 <= accept <= high")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")


def _without_selfhash(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != "selfhash"}


def finalize_result_hash_and_artifact_bytes(result: dict[str, Any]) -> dict[str, Any]:
    artifact = result.setdefault("artifact_bytes", {})
    if not isinstance(artifact, dict):
        raise TypeError("artifact_bytes must be a dict")
    artifact.setdefault("candidate_checkpoint", 0)
    artifact.setdefault("temporary_checkpoint", 0)
    artifact["receipt_json"] = 0
    for _ in range(4):
        next_size = json_artifact_nbytes(_without_selfhash(result))
        if artifact["receipt_json"] == next_size:
            break
        artifact["receipt_json"] = next_size
    result["selfhash"] = canonical_json_hash(_without_selfhash(result))
    return result


def _append_failure(existing: str | None, message: str) -> str:
    return message if not existing else f"{existing}; {message}"


def enforce_postconditions(
    result: dict[str, Any],
    *,
    require_restore: bool,
    require_disk_hashes: bool,
) -> dict[str, Any]:
    if require_restore and result.get("restored") is not True:
        result["status"] = "hard_fail"
        result["failure"] = _append_failure(result.get("failure"), "postcondition_restore_hash_mismatch")
    if require_disk_hashes:
        pre = result.get("disk_hashes_pre")
        post = result.get("disk_hashes_post")
        if not isinstance(pre, dict) or not pre or not isinstance(post, dict) or pre != post:
            result["status"] = "hard_fail"
            result["disk_hashes_equal"] = False
            result["failure"] = _append_failure(result.get("failure"), "postcondition_disk_hash_mismatch_or_empty")
    return result


def _safe_open() -> Any:
    from safetensors import safe_open

    return safe_open


def load_index(model_dir: Path) -> dict[str, Any]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(data.get("weight_map"), dict):
        raise ValueError(f"invalid safetensors index: {index_path}")
    return data


def _load_one_tensor(shard_path: Path, tensor_name: str) -> torch.Tensor:
    safe_open = _safe_open()
    with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
        if tensor_name not in set(handle.keys()):
            raise KeyError(f"{tensor_name} missing from {shard_path}")
        return handle.get_tensor(tensor_name)


def _tensor_summary(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "sha256": tensor_sha256(tensor),
        "raw_payload_sha256": raw_tensor_sha256(tensor),
        "numel": int(tensor.numel()),
        "bytes": int(tensor.untyped_storage().nbytes()),
    }


def raw_tensor_sha256(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    if contiguous.dtype is torch.bfloat16:
        raw = contiguous.view(torch.uint16).numpy().tobytes()
    else:
        raw = contiguous.numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _target_weight_map(index: dict[str, Any], names: list[str]) -> dict[str, str]:
    weight_map = {str(k): str(v) for k, v in index["weight_map"].items()}
    missing = [name for name in names if name not in weight_map]
    if missing:
        raise KeyError(f"missing required tensors: {missing}")
    return {name: weight_map[name] for name in names}


def _all_shard_paths(model_dir: Path, index: dict[str, Any]) -> list[Path]:
    shards = sorted({str(value) for value in index["weight_map"].values()})
    if not shards:
        raise ValueError(f"empty safetensors weight_map for {model_dir}")
    return [model_dir / shard for shard in shards]


def _construction_manifest(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    construction = data.get("construction")
    if not isinstance(construction, dict):
        raise ValueError("manifest missing construction entry")
    if construction.get("file_sha256") != EXPECTED_CONSTRUCTION_FILE_SHA256:
        raise ValueError("construction file hash in manifest does not match frozen spec")
    if construction.get("input_ids_tensor_sha256") != EXPECTED_CONSTRUCTION_TENSOR_SHA256:
        raise ValueError("construction tensor hash in manifest does not match frozen spec")
    if construction.get("shape") != EXPECTED_CONSTRUCTION_SHAPE:
        raise ValueError("construction shape in manifest does not match frozen spec")
    if construction.get("logical_segments") != [4, 5, 6]:
        raise ValueError("construction logical segments must be [4, 5, 6]")
    return data


def _load_construction_tensor(construction: dict[str, Any]) -> torch.Tensor:
    path = Path(construction["path"])
    if sha256_file(path) != EXPECTED_CONSTRUCTION_FILE_SHA256:
        raise ValueError("construction safetensors file sha256 mismatch")
    tensor = _load_one_tensor(path, "input_ids")
    if list(tensor.shape) != EXPECTED_CONSTRUCTION_SHAPE:
        raise ValueError(f"construction input_ids shape mismatch: {list(tensor.shape)}")
    if raw_tensor_sha256(tensor) != EXPECTED_CONSTRUCTION_TENSOR_SHA256:
        raise ValueError("construction input_ids tensor sha256 mismatch")
    return tensor


def enforce_exact_physical_gpu(config: RunnerConfig) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != config.physical_gpu or "," in visible:
        raise RuntimeError(f"PCQR-V10.2 requires CUDA_VISIBLE_DEVICES exactly {config.physical_gpu!r}; got {visible!r}")


def source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve()
    core = here.with_name("pareto_code_proximal_refinement.py")
    tests = here / "__missing__"
    test_path = here.parent / "tests" / "test_run_pcqr_v102_single_module.py"
    out = {
        "runner": sha256_file(here),
        "core": sha256_file(core),
    }
    if test_path.is_file():
        out["test"] = sha256_file(test_path)
    else:
        out["test"] = f"missing:{tests}"
    try:
        out["git_head"] = (
            __import__("subprocess")
            .check_output(["git", "rev-parse", "HEAD"], cwd=here.parents[2], text=True, stderr=__import__("subprocess").DEVNULL)
            .strip()
        )
    except Exception:
        out["git_head"] = "unavailable"
    return out


def build_anchor_from_tensors(tensors: dict[str, torch.Tensor]) -> AnchorW3:
    codes = unpack_weight_codes(tensors["qweight"]).contiguous()
    repacked = pack_weight_codes(codes)
    if not torch.equal(repacked.cpu(), tensors["qweight"].cpu()):
        raise ValueError("target qweight unpack/repack is not byte-exact")
    zeros = _unpack_zero_codes(tensors["qzeros"], bits=BITS, out_features=tensors["scales"].shape[1]).long() + 1
    return AnchorW3(
        codes=codes,
        scales=tensors["scales"].t().contiguous(),
        qzeros=zeros.t().contiguous(),
        group_size=GROUP_SIZE,
        qmin=0,
        qmax=7,
        deployment_dtype=torch.bfloat16,
    )


def run_cpu_preflight(config: RunnerConfig, output_dir: Path) -> dict[str, Any]:
    enforce_exact_physical_gpu(config)
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    manifest = _construction_manifest(config.manifest_path)
    construction_tensor = _load_construction_tensor(manifest["construction"])

    anchor_index = load_index(config.anchor_model_dir)
    fp_index = load_index(config.fp_model_dir)
    qnames = [f"{config.target_module}.{suffix}" for suffix in ("qweight", "qzeros", "scales")]
    fname = f"{config.target_module}.weight"
    qmap = _target_weight_map(anchor_index, qnames)
    fmap = _target_weight_map(fp_index, [fname])
    target_shards = sorted(set(qmap.values()))
    if len(target_shards) != 1:
        raise ValueError("target qweight/qzeros/scales must be co-located in one shard")
    quant_shard = config.anchor_model_dir / target_shards[0]
    fp_shard = config.fp_model_dir / fmap[fname]
    q_tensors = {name.rsplit(".", 1)[-1]: _load_one_tensor(quant_shard, name) for name in qnames}
    fp_weight = _load_one_tensor(fp_shard, fname)
    anchor = build_anchor_from_tensors(q_tensors)
    if fp_weight.ndim != 2 or list(fp_weight.shape) != list(anchor.codes.shape):
        raise ValueError(f"FP target weight shape {list(fp_weight.shape)} does not match anchor codes {list(anchor.codes.shape)}")
    if anchor.codes.shape[1] % GROUP_SIZE != 0:
        raise ValueError("target in_features must be divisible by 128")

    test_path = Path(__file__).resolve().parent / "tests" / "test_run_pcqr_v102_single_module.py"
    tracked_paths = [
        config.manifest_path,
        Path(manifest["construction"]["path"]),
        config.anchor_model_dir / "model.safetensors.index.json",
        config.fp_model_dir / "model.safetensors.index.json",
        fp_shard,
        Path(__file__).resolve(),
        Path(__file__).with_name("pareto_code_proximal_refinement.py").resolve(),
    ]
    if test_path.is_file():
        tracked_paths.append(test_path)
    tracked_paths.extend(_all_shard_paths(config.anchor_model_dir, anchor_index))
    pre_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    post_hashes = {str(path): sha256_file(path) for path in tracked_paths}
    if not pre_hashes or pre_hashes != post_hashes:
        raise RuntimeError("CPU preflight pre/post file hashes changed or were empty")
    result: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "mode": "cpu_preflight",
        "status": "pass",
        "cuda_imported_or_initialized": False,
        "full_model_loaded": False,
        "target_module": config.target_module,
        "physical_gpu_required": config.physical_gpu,
        "protocol": dataclasses.asdict(config),
        "construction": {
            "path": manifest["construction"]["path"],
            "logical_segments": manifest["construction"]["logical_segments"],
            "input_ids": _tensor_summary(construction_tensor),
        },
        "anchor": {
            "model_dir": str(config.anchor_model_dir),
            "target_shard": str(quant_shard),
            "target_shard_sha256": sha256_file(quant_shard),
            "layout": "checkpoint scales [groups,out] -> PCQR scales [out,groups]; qzeros unpack +1",
            "backend": "torch W3/G128",
            "tensors": {name: _tensor_summary(tensor) for name, tensor in q_tensors.items()},
            "pcqr_codes_shape": list(anchor.codes.shape),
            "pcqr_scales_shape": list(anchor.scales.shape),
            "pcqr_qzeros_shape": list(anchor.qzeros.shape),
            "anchor_spec_hash": anchor.spec_hash(),
        },
        "fp": {
            "model_dir": str(config.fp_model_dir),
            "target_shard": str(fp_shard),
            "target_shard_sha256": sha256_file(fp_shard),
            "only_target_tensor_read": fname,
            "target_weight": _tensor_summary(fp_weight),
        },
        "hashes": {
            "sources": source_hashes(),
            "pre": pre_hashes,
            "post": post_hashes,
            "pre_post_equal": pre_hashes == post_hashes,
        },
        "counts": {
            "baseline_forward": 0,
            "replay_forward": 0,
            "full_forward": 0,
            "backward": 0,
            "replay_attempt": 0,
            "true_terminal_calls": 0,
            "proposal_attempt": 0,
            "proposal_returned": 0,
            "materialization": 0,
            "local_kernel_forward": 0,
        },
        "bytes": {
            "cpu_tensor_bytes_approx": int(sum(t.untyped_storage().nbytes() for t in [construction_tensor, fp_weight, *q_tensors.values()])),
            "gpu_tensor_bytes_approx": 0,
            "temporary_checkpoint_bytes": 0,
        },
        "wall_seconds": {"preflight": time.perf_counter() - started},
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
    }
    finalize_result_hash_and_artifact_bytes(result)
    write_json_exclusive(output_dir / "preflight_result.json", result)
    return result


def _module_output(module: Any, x: torch.Tensor) -> torch.Tensor:
    out = module(x)
    if isinstance(out, tuple):
        return out[0]
    return out


def audit_real_packed_kernel(
    module: Any,
    x: torch.Tensor,
    hard_weight: torch.Tensor,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    device = module.qweight.device if hasattr(module, "qweight") else x.device
    x_device = x.detach().to(device=device)
    with torch.no_grad():
        actual = _module_output(module, x_device).detach().float().cpu()
        reference_weight = hard_weight.detach().to(device=device, dtype=x_device.dtype)
        expected = (x_device @ reference_weight.t()).detach().float().cpu()
    max_abs = float((actual - expected).abs().max().item()) if actual.numel() else 0.0
    ok = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol))
    if not ok:
        raise RuntimeError(f"packed runtime audit mismatch: max_abs={max_abs}, atol={atol}, rtol={rtol}")
    return {"passed": ok, "max_abs": max_abs, "atol": atol, "rtol": rtol, "counted_as": "local_kernel_forward"}


def snapshot_module_qparams(module: Any) -> dict[str, torch.Tensor]:
    return {
        "qweight": module.qweight.detach().clone(),
        "scales": module.scales.detach().clone(),
        "qzeros": module.qzeros.detach().clone(),
    }


def restore_module_qparams(module: Any, snapshot: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        module.qweight.copy_(snapshot["qweight"].to(module.qweight.device))
        module.scales.copy_(snapshot["scales"].to(module.scales.device))
        module.qzeros.copy_(snapshot["qzeros"].to(module.qzeros.device))


def apply_materialized_to_module(module: Any, materialized: Any) -> None:
    with torch.no_grad():
        module.qweight.copy_(pack_weight_codes(materialized.codes.cpu()).to(module.qweight.device))
        module.scales.copy_(materialized.scales.t().to(module.scales.device, dtype=module.scales.dtype))


def raw_qparam_hashes(module: Any) -> dict[str, str]:
    return {
        "qweight": tensor_sha256(module.qweight.detach().cpu()),
        "scales": tensor_sha256(module.scales.detach().cpu()),
        "qzeros": tensor_sha256(module.qzeros.detach().cpu()),
    }


def sparse_transaction_payload(trial: Any) -> dict[str, Any]:
    scales = trial.materialized.scales.detach().cpu().contiguous()
    if scales.dtype == torch.float16:
        raw_scale_encoding = "fp16_uint16_little_endian_base64"
        raw_tensor = scales.view(torch.uint16)
    elif scales.dtype == torch.bfloat16:
        raw_scale_encoding = "bf16_uint16_little_endian_base64"
        raw_tensor = scales.view(torch.uint16)
    else:
        raw_scale_encoding = f"{scales.dtype}_raw_bytes_base64"
        raw_tensor = scales
    raw_bytes = raw_tensor.numpy().tobytes()
    return {
        "source_current_hash": trial.source_current_hash,
        "trial_hash": trial.trial_hash,
        "certificate_hash": trial.certificate_hash,
        "selected_code_flat_indices": list(trial.selected_code_indices),
        "selected_code_directions": list(trial.selected_code_directions),
        "selected_scale_group_indices": list(trial.selected_scale_group_indices),
        "trial_scales_shape": list(scales.shape),
        "trial_scales_dtype": str(scales.dtype),
        "trial_scales_tensor_sha256": tensor_sha256(scales),
        "trial_scales_raw_encoding": raw_scale_encoding,
        "trial_scales_raw_base64": base64.b64encode(raw_bytes).decode("ascii"),
        "note": "Exact transaction payload from the unique proposal. Code/scale index lists are sparse metadata; trial scales are exact full raw storage bytes. No checkpoint or model patch is exported.",
    }


def json_artifact_nbytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")) + 1


def _receipt_status(receipt: Any) -> str:
    kind = getattr(getattr(receipt, "kind", None), "value", str(getattr(receipt, "kind", "")))
    if kind == "nonzero" and bool(getattr(receipt, "success", False)):
        return "nonzero_commit"
    if kind == "rollback":
        return "rollback"
    if kind == "zero":
        return "zero"
    if kind in {"reject", "fallback"}:
        return "reject"
    return "hard_fail"


def run_fake_transaction_for_tests(
    *,
    module: Any,
    state: SliceState,
    trial_builder: Callable[[], Any],
    transaction_runner: Callable[[Any, Callable[[Any], float]], Any],
    x_for_kernel: torch.Tensor,
    output_dir: Path,
    config: RunnerConfig | None = None,
) -> dict[str, Any]:
    """Small dependency-injected transaction harness used by CPU tests."""

    cfg = RunnerConfig() if config is None else config
    output_dir.mkdir(parents=True, exist_ok=False)
    before = snapshot_module_qparams(module)
    before_hashes = raw_qparam_hashes(module)
    counts = {
        "baseline_forward": 0,
        "replay_forward": 0,
        "full_forward": 0,
        "backward": 0,
        "replay_attempt": 0,
        "true_terminal_calls": 0,
        "proposal_attempt": 0,
        "proposal_returned": 0,
        "materialization": 0,
        "local_kernel_forward": 0,
    }
    status = "hard_fail"
    receipt: Any = None
    payload: dict[str, Any] | None = None
    failure: str | None = None
    try:
        audit_real_packed_kernel(module, x_for_kernel, state.current.hard_weight, atol=cfg.kernel_audit_atol, rtol=cfg.kernel_audit_rtol)
        counts["local_kernel_forward"] += 1
        counts["proposal_attempt"] += 1
        try:
            trial = trial_builder()
        except ValueError as exc:
            failure = repr(exc)
            status = "zero" if "MGDA" in str(exc) or "common descent" in str(exc) else "reject"
            trial = None
        if trial is not None:
            counts["proposal_returned"] += 1
            counts["materialization"] += 1
            payload = sparse_transaction_payload(trial)

            def true_terminal_risk(materialized: Any) -> float:
                counts["replay_attempt"] += 1
                apply_materialized_to_module(module, materialized)
                audit_real_packed_kernel(module, x_for_kernel, materialized.hard_weight, atol=cfg.kernel_audit_atol, rtol=cfg.kernel_audit_rtol)
                counts["local_kernel_forward"] += 1
                counts["replay_forward"] += 3
                counts["full_forward"] += 3
                return 0.0

            receipt = transaction_runner(trial, true_terminal_risk)
            status = _receipt_status(receipt)
            counts["true_terminal_calls"] = int(getattr(receipt, "true_terminal_calls", 0))
    except Exception as exc:
        failure = repr(exc)
        status = "hard_fail"
    finally:
        try:
            restore_module_qparams(module, before)
        except Exception as exc:
            failure = f"{failure}; restore_failed={exc!r}" if failure else f"restore_failed={exc!r}"
            status = "hard_fail"
    after_hashes = raw_qparam_hashes(module)
    restored = before_hashes == after_hashes
    result: dict[str, Any] = {
        "status": status,
        "failure": failure,
        "counts": counts,
        "receipt": None if receipt is None else dataclasses.asdict(receipt) if dataclasses.is_dataclass(receipt) else str(receipt),
        "exact_transaction_payload": payload,
        "pre_restore_hashes": before_hashes,
        "post_restore_hashes": after_hashes,
        "restored": restored,
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
    }
    enforce_postconditions(result, require_restore=True, require_disk_hashes=False)
    finalize_result_hash_and_artifact_bytes(result)
    write_json_exclusive(output_dir / "receipt.json", result)
    return result


def run_cuda_transaction(config: RunnerConfig, output_dir: Path) -> dict[str, Any]:
    """Run the pre-registered CUDA path.  This function is intentionally cold."""

    enforce_exact_physical_gpu(config)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA device is required")
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    counts = {
        "baseline_forward": 0,
        "replay_forward": 0,
        "full_forward": 0,
        "backward": 0,
        "replay_attempt": 0,
        "true_terminal_calls": 0,
        "proposal_attempt": 0,
        "proposal_returned": 0,
        "materialization": 0,
        "local_kernel_forward": 0,
        "certificate_copy_cpu_bytes": 0,
    }
    wall: dict[str, float] = {}
    receipt: Any = None
    payload: dict[str, Any] | None = None
    failure: str | None = None
    status = "hard_fail"
    pre_disk_hashes: dict[str, str] = {}
    post_disk_hashes: dict[str, str] = {}
    module_snapshot: dict[str, torch.Tensor] | None = None
    module: Any = None
    original_raw_hashes: dict[str, str] | None = None
    final_raw_hashes: dict[str, str] | None = None
    try:
        preflight_dir = output_dir / "preflight"
        preflight = run_cpu_preflight(config, preflight_dir)
        pre_disk_hashes = dict(preflight["hashes"]["pre"])
        import torch.nn.functional as F

        from research_propagation.select_counterfactual_blocks import load_checkpoint

        construction = _load_construction_tensor(_construction_manifest(config.manifest_path)["construction"])
        t0 = time.perf_counter()
        model, _ = load_checkpoint(
            str(config.anchor_model_dir),
            loader="transformers",
            dtype=torch.bfloat16,
            device=torch.device("cuda:0"),
            gptq_backend="torch",
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        module = model.get_submodule(config.target_module)
        module_snapshot = snapshot_module_qparams(module)
        original_raw_hashes = raw_qparam_hashes(module)
        wall["load_quant_full_model"] = time.perf_counter() - t0

        captured_x_raw: list[torch.Tensor] = []
        captured_x_algo: list[torch.Tensor] = []
        terminal_grads: list[torch.Tensor] = []
        baseline_nll: list[float] = []

        def hook(_module: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            x_raw_gpu = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            captured_x_raw.append(x_raw_gpu.cpu())
            captured_x_algo.append(x_raw_gpu.float().cpu())
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                grad_gpu = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                terminal_grads.append((grad_gpu.t() @ x_raw_gpu.float()).detach().cpu())
                return gradient

            output.register_hook(backward)

        handle = module.register_forward_hook(hook)
        t0 = time.perf_counter()
        try:
            for row in construction:
                ids = row.reshape(1, -1).to("cuda:0")
                logits = model(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
                baseline_nll.append(float(loss.detach().cpu().item()))
                counts["baseline_forward"] += 1
                counts["full_forward"] += 1
                loss.backward()
                counts["backward"] += 1
                del loss, logits, ids
        finally:
            handle.remove()
        if counts["baseline_forward"] != 3 or counts["backward"] != 3 or len(captured_x_raw) != 3 or len(captured_x_algo) != 3 or len(terminal_grads) != 3:
            raise RuntimeError("expected exactly three construction forward/backward folds")
        wall["three_fold_forward_backward"] = time.perf_counter() - t0

        q_tensors = {
            "qweight": module.qweight.detach().cpu(),
            "qzeros": module.qzeros.detach().cpu(),
            "scales": module.scales.detach().cpu(),
        }
        anchor_cpu = build_anchor_from_tensors(q_tensors)
        anchor = AnchorW3(
            codes=anchor_cpu.codes.to("cuda:0"),
            scales=anchor_cpu.scales.to("cuda:0"),
            qzeros=anchor_cpu.qzeros.to("cuda:0"),
            group_size=anchor_cpu.group_size,
            qmin=anchor_cpu.qmin,
            qmax=anchor_cpu.qmax,
            deployment_dtype=anchor_cpu.deployment_dtype,
        )
        current = materialize_w3_slice_from_storage(anchor, anchor.codes, anchor.scales, anchor.qzeros)
        state = SliceState(anchor, current, materialize_w3_slice_from_storage(anchor, anchor.codes, anchor.scales, anchor.qzeros))
        state.trust_radius = config.initial_trust_radius
        fp_index = load_index(config.fp_model_dir)
        fp_shard = config.fp_model_dir / _target_weight_map(fp_index, [f"{config.target_module}.weight"])[f"{config.target_module}.weight"]
        fp_weight = _load_one_tensor(fp_shard, f"{config.target_module}.weight").to("cuda:0").float()
        x = torch.cat(captured_x_algo, dim=0).to("cuda:0")
        y_float = x @ fp_weight.t()
        terminal_weight_grad = torch.stack(terminal_grads).mean(dim=0).to("cuda:0")

        audit_real_packed_kernel(module, captured_x_raw[0][: min(8, captured_x_raw[0].shape[0])], state.current.hard_weight, atol=config.kernel_audit_atol, rtol=config.kernel_audit_rtol)
        counts["local_kernel_forward"] += 1
        t0 = time.perf_counter()
        counts["proposal_attempt"] += 1
        try:
            trial = build_pcqr_v102_pipeline_trial(
                state,
                x=x,
                y_float=y_float,
                terminal_weight_grad=terminal_weight_grad,
                max_code_flips=config.max_code_flips,
                max_flip_fraction=config.max_flip_fraction,
                max_scale_groups=config.max_scale_groups,
                max_scale_fraction=config.max_scale_fraction,
                max_abs_log_scale_step=config.max_abs_log_scale_step,
                scale_alpha=config.scale_alpha,
                damping=config.damping,
                abs_norm_eps=config.abs_norm_eps,
                rel_norm_eps=config.rel_norm_eps,
            )
        except ValueError as exc:
            failure = repr(exc)
            status = "zero" if "MGDA" in str(exc) or "common descent" in str(exc) else "reject"
            trial = None
        if trial is None:
            wall["proposal_build"] = time.perf_counter() - t0
            raise StopIteration("proposal did not return a materialized trial")
        counts["proposal_returned"] += 1
        counts["materialization"] += 1
        payload = sparse_transaction_payload(trial)
        counts["certificate_copy_cpu_bytes"] = int(
            trial.continuous_target_step.detach().cpu().untyped_storage().nbytes()
            + trial.qparam_direction.detach().cpu().untyped_storage().nbytes()
            + trial.realized_scale_step.detach().cpu().untyped_storage().nbytes()
            + trial.scale_costs.detach().cpu().untyped_storage().nbytes()
        )
        wall["proposal_build"] = time.perf_counter() - t0

        def true_terminal_risk(materialized: Any) -> float:
            counts["replay_attempt"] += 1
            apply_materialized_to_module(module, materialized)
            audit_real_packed_kernel(module, captured_x_raw[0][: min(8, captured_x_raw[0].shape[0])], materialized.hard_weight, atol=config.kernel_audit_atol, rtol=config.kernel_audit_rtol)
            counts["local_kernel_forward"] += 1
            replay_values: list[float] = []
            with torch.no_grad():
                for row in construction:
                    ids = row.reshape(1, -1).to("cuda:0")
                    logits = model(input_ids=ids, use_cache=False).logits
                    replay_values.append(float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).cpu().item()))
                    counts["replay_forward"] += 1
                    counts["full_forward"] += 1
            return float(sum(replay_values) / len(replay_values))

        limits = TrustRegionLimits(
            step_code_flip=config.step_code_flip_ratio,
            anchor_code_flip=config.anchor_code_flip_ratio,
            step_response_ratio=config.step_response_ratio,
            anchor_response_ratio=config.anchor_response_ratio,
            max_step_scale_groups=config.max_scale_groups,
            max_step_scale_fraction=config.max_scale_fraction,
            max_anchor_scale_groups=config.max_scale_groups,
            max_anchor_scale_fraction=config.max_scale_fraction,
            max_step_abs_log_scale_drift=config.max_abs_log_scale_step,
            max_anchor_abs_log_scale_drift=config.max_abs_log_scale_step,
            eps=1e-12,
        )
        policy = RadiusPolicy(accept_threshold=config.rho_accept, high_threshold=config.rho_high, min_pred_magnitude=config.min_pred_magnitude)
        t0 = time.perf_counter()
        receipt = run_transactional_round(
            state,
            trial,
            x=x,
            y_float=y_float,
            fp_weight=fp_weight,
            terminal_weight_grad=terminal_weight_grad,
            limits=limits,
            radius_policy=policy,
            true_terminal_risk=true_terminal_risk,
            true_terminal_start=float(sum(baseline_nll) / len(baseline_nll)),
            terminal_tolerance=config.nll_tolerance,
            bias_element_atol=config.bias_atol,
            bias_element_rtol=config.bias_rtol,
            bias_response_atol=config.bias_atol,
            bias_response_rtol=config.bias_rtol,
        )
        wall["transaction_and_replay"] = time.perf_counter() - t0
        counts["true_terminal_calls"] = int(getattr(receipt, "true_terminal_calls", 0))
        status = _receipt_status(receipt)
    except StopIteration:
        pass
    except Exception as exc:
        failure = repr(exc)
        status = "hard_fail"
    finally:
        if module is not None and module_snapshot is not None:
            try:
                restore_module_qparams(module, module_snapshot)
                final_raw_hashes = raw_qparam_hashes(module)
            except Exception as exc:
                failure = f"{failure}; restore_failed={exc!r}" if failure else f"restore_failed={exc!r}"
                status = "hard_fail"
        try:
            post_disk_hashes = {path: sha256_file(Path(path)) for path in pre_disk_hashes}
        except Exception as exc:
            failure = f"{failure}; post_hash_failed={exc!r}" if failure else f"post_hash_failed={exc!r}"
            status = "hard_fail"
    restored = original_raw_hashes is not None and final_raw_hashes is not None and original_raw_hashes == final_raw_hashes
    disk_hashes_equal = bool(pre_disk_hashes) and pre_disk_hashes == post_disk_hashes
    result: dict[str, Any] = {
        "runner": RUNNER_VERSION,
        "status": status,
        "failure": failure,
        "target_module": config.target_module,
        "protocol": dataclasses.asdict(config),
        "counts": counts,
        "wall_seconds": {**wall, "total": time.perf_counter() - started},
        "receipt": None if receipt is None else dataclasses.asdict(receipt),
        "exact_transaction_payload": payload,
        "pre_restore_hashes": original_raw_hashes,
        "post_restore_hashes": final_raw_hashes,
        "restored": restored,
        "disk_hashes_pre": pre_disk_hashes,
        "disk_hashes_post": post_disk_hashes,
        "disk_hashes_equal": disk_hashes_equal,
        "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "artifact_bytes": {"receipt_json": 0, "candidate_checkpoint": 0, "temporary_checkpoint": 0},
        "source_hashes": source_hashes(),
    }
    enforce_postconditions(result, require_restore=True, require_disk_hashes=True)
    finalize_result_hash_and_artifact_bytes(result)
    write_json_exclusive(output_dir / "receipt.json", result)
    return result


def _load_config_from_args(args: argparse.Namespace) -> RunnerConfig:
    return RunnerConfig(
        anchor_model_dir=args.anchor_model_dir,
        fp_model_dir=args.fp_model_dir,
        manifest_path=args.manifest_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-model-dir", type=Path, default=ANCHOR_MODEL_DIR)
    parser.add_argument("--fp-model-dir", type=Path, default=FP_MODEL_DIR)
    parser.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--preflight-only", action="store_true", help="run CPU preflight only")
    args = parser.parse_args()
    config = _load_config_from_args(args)
    if args.preflight_only:
        result = run_cpu_preflight(config, args.output_dir)
    else:
        result = run_cuda_transaction(config, args.output_dir)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "selfhash": result["selfhash"]}, sort_keys=True))


if __name__ == "__main__":
    main()
