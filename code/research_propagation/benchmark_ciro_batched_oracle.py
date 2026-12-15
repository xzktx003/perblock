"""Single-module CUDA microbenchmark for the CIRO batched oracle.

This is a narrow diagnostic CLI.  It does not load a model, calibration data,
or audit data; it only reads one frozen quantized module geometry and runs the
pure tensor CIRO oracle on a fixed row chunk.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Mapping

import torch

from research_propagation.certified_implicit_root_oracle import exact_row_group_oracle, exact_row_oracle
from research_propagation.collect_ciro_full_root_streaming import (
    GROUP_SIZE,
    RootPair,
    batched_w3_g128_row_chunk_oracle,
)
from research_propagation.evaluate_ciro_real_geometry_gate import load_quant_state


PROTOCOL = "ciro_batched_oracle_single_module_microbenchmark_v1"
FIXED_MODULE = "model.layers.18.mlp.down_proj"
FIXED_ROW_START = 0
FIXED_ROW_CHUNK = 64
TIMED_REPEATS = 3
WARMUP_REPEATS = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json_no_overwrite(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(data)


def failure_path(output: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    return output.with_name(f"{output.name}.failure-{stamp}.json")


def write_failure(output: Path, *, phase: str, error: BaseException, context: Mapping[str, Any] | None = None) -> None:
    payload = {
        "protocol": PROTOCOL,
        "status": "failed",
        "phase": phase,
        "error_type": type(error).__name__,
        "error": str(error),
        "created_at_utc": utc_now(),
        "model_not_loaded": True,
        "audit_not_accessed": True,
        "materialized_pairs0": True,
        "not_scientific_result": True,
        "context": dict(context or {}),
    }
    write_json_no_overwrite(failure_path(output), payload)


def require_single_cuda2() -> dict[str, Any]:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "2":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be exactly '2'")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError("torch.cuda.device_count() must be exactly 1")
    return {
        "cuda_visible_devices": visible,
        "torch_cuda_device_count": count,
        "logical_device": "cuda:0",
        "physical_device": "2",
        "device_name": torch.cuda.get_device_name(0),
    }


def resolve_fixed_module_shard(model_dir: Path, index_path: Path) -> Path:
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping):
        raise ValueError("model index must contain a weight_map")
    tensor_names = [f"{FIXED_MODULE}.{kind}" for kind in ("qweight", "qzeros", "scales")]
    shard_names = {str(weight_map.get(name, "")) for name in tensor_names}
    if "" in shard_names or len(shard_names) != 1:
        raise ValueError("fixed module quant tensors must exist in one indexed shard")
    shard_path = model_dir / next(iter(shard_names))
    if not shard_path.is_file():
        raise FileNotFoundError(f"indexed model shard is missing: {shard_path}")
    return shard_path


def expected_hash_gate(
    *,
    model_dir: Path,
    protocol_path: Path,
    expected_protocol_sha256: str,
    expected_runner_sha256: str,
    expected_core_sha256: str,
    expected_canonical_core_sha256: str,
    expected_loader_sha256: str,
    expected_model_index_sha256: str,
    expected_shard_sha256: str,
    runner_path: Path,
    core_path: Path,
    canonical_core_path: Path,
    loader_path: Path,
) -> dict[str, Any]:
    index_path = model_dir / "model.safetensors.index.json"
    protocol_sha = sha256_file(protocol_path)
    runner_sha = sha256_file(runner_path)
    core_sha = sha256_file(core_path)
    canonical_core_sha = sha256_file(canonical_core_path)
    loader_sha = sha256_file(loader_path)
    index_sha = sha256_file(index_path)
    if protocol_sha != expected_protocol_sha256:
        raise ValueError("protocol sha256 mismatch")
    if runner_sha != expected_runner_sha256:
        raise ValueError("runner source sha256 mismatch")
    if core_sha != expected_core_sha256:
        raise ValueError("core source sha256 mismatch")
    if canonical_core_sha != expected_canonical_core_sha256:
        raise ValueError("canonical core source sha256 mismatch")
    if loader_sha != expected_loader_sha256:
        raise ValueError("quant-state loader source sha256 mismatch")
    if index_sha != expected_model_index_sha256:
        raise ValueError("model index sha256 mismatch")
    shard_path = resolve_fixed_module_shard(model_dir, index_path)
    shard_sha = sha256_file(shard_path)
    if shard_sha != expected_shard_sha256:
        raise ValueError("model shard sha256 mismatch")
    return {
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha,
        "runner_path": str(runner_path),
        "runner_sha256": runner_sha,
        "core_path": str(core_path),
        "core_sha256": core_sha,
        "canonical_core_path": str(canonical_core_path),
        "canonical_core_sha256": canonical_core_sha,
        "loader_path": str(loader_path),
        "loader_sha256": loader_sha,
        "model_index_path": str(index_path),
        "model_index_sha256": index_sha,
        "shard_path": str(shard_path),
        "shard_sha256": shard_sha,
    }


def deterministic_two_fold_terms(*, row_start: int, rows: int, in_features: int, device: torch.device) -> torch.Tensor:
    row_ids = torch.arange(row_start, row_start + rows, dtype=torch.float64, device=device).view(rows, 1)
    cols = torch.arange(in_features, dtype=torch.float64, device=device).view(1, in_features)
    phase = cols + (row_ids + 1.0) * 0.6180339887498949
    fold0 = torch.sin(phase * 0.17320508075688773) + 0.25 * torch.cos(phase * 0.071)
    fold1 = torch.cos(phase * 0.131) - 0.20 * torch.sin(phase * 0.097)
    return torch.stack([fold0, fold1], dim=0).float()


def cpu_exact_rows(
    *,
    module_name: str,
    row_start: int,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    groups: range,
    strict_safe: bool,
) -> list[RootPair]:
    roots = []
    for local_row in range(codes.shape[0]):
        group_results = []
        for group in groups:
            start = group * GROUP_SIZE
            stop = start + GROUP_SIZE
            group_results.append(
                exact_row_group_oracle(
                    module=module_name,
                    row=row_start + local_row,
                    group=group,
                    codes=codes[local_row, start:stop].tolist(),
                    scales=scales[local_row, group],
                    zeros=zeros[local_row, group],
                    fold_terms=(
                        fold_terms[0, local_row, start:stop].tolist(),
                        fold_terms[1, local_row, start:stop].tolist(),
                    ),
                    group_start_col=start,
                    strict_safe=strict_safe,
                )
            )
        root = exact_row_oracle(group_results)
        if root is not None:
            roots.append(root)
    return roots


def compare_roots(actual: list[RootPair], expected: list[RootPair], *, atol: float = 1e-5) -> dict[str, Any]:
    if len(actual) != len(expected):
        return {"passed": False, "reason": "row root count mismatch", "actual": len(actual), "expected": len(expected)}
    for left, right in zip(actual, expected, strict=True):
        if (left.id, left.receiver_col, left.supplier_col, left.group, left.row) != (
            right.id,
            right.receiver_col,
            right.supplier_col,
            right.group,
            right.row,
        ):
            return {"passed": False, "reason": "id/coordinate mismatch", "actual": left.to_dict(), "expected": right.to_dict()}
        diffs = [
            abs(left.fold_linear[0] - right.fold_linear[0]),
            abs(left.fold_linear[1] - right.fold_linear[1]),
            abs(left.robust_cost - right.robust_cost),
            abs(left.mean_cost - right.mean_cost),
        ]
        if any(value > atol for value in diffs):
            return {"passed": False, "reason": "numeric mismatch", "max_abs_diff": max(diffs), "actual": left.to_dict(), "expected": right.to_dict()}
    return {"passed": True, "rows": len(actual), "atol": atol}


def run_once(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    device: torch.device,
    oracle: Callable[..., Mapping[str, Any]] = batched_w3_g128_row_chunk_oracle,
) -> tuple[Mapping[str, Any], float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = oracle(
        module_name=FIXED_MODULE,
        row_start=FIXED_ROW_START,
        codes=codes.to(device),
        scales=scales.to(device),
        zeros=zeros.to(device),
        fold_terms=fold_terms.to(device),
        strict_safe=True,
    )
    torch.cuda.synchronize()
    return result, time.perf_counter() - started


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    phase = "preflight"
    try:
        context = {
            "fixed_module": FIXED_MODULE,
            "row_start": FIXED_ROW_START,
            "row_chunk": FIXED_ROW_CHUNK,
            "warmup_repeats": WARMUP_REPEATS,
            "timed_repeats": TIMED_REPEATS,
            "model_not_loaded": True,
            "audit_not_accessed": True,
            "not_scientific_result": True,
        }
        runner_path = Path(__file__)
        core_path = Path(batched_w3_g128_row_chunk_oracle.__code__.co_filename)
        canonical_core_path = Path(exact_row_group_oracle.__code__.co_filename)
        loader_path = Path(load_quant_state.__code__.co_filename)
        hashes = expected_hash_gate(
            model_dir=Path(args.model_dir),
            protocol_path=Path(args.protocol),
            expected_protocol_sha256=args.expected_protocol_sha256,
            expected_runner_sha256=args.expected_runner_sha256,
            expected_core_sha256=args.expected_core_sha256,
            expected_canonical_core_sha256=args.expected_canonical_core_sha256,
            expected_loader_sha256=args.expected_loader_sha256,
            expected_model_index_sha256=args.expected_model_index_sha256,
            expected_shard_sha256=args.expected_shard_sha256,
            runner_path=runner_path,
            core_path=core_path,
            canonical_core_path=canonical_core_path,
            loader_path=loader_path,
        )
        phase = "load_quant_state"
        codes_all, zeros_all, scales_all, index_path, shard_path = load_quant_state(Path(args.model_dir), FIXED_MODULE)
        if codes_all.shape[0] < FIXED_ROW_CHUNK:
            raise ValueError("fixed module does not contain the required row_chunk")
        codes = codes_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        zeros = zeros_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        scales = scales_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        terms_cpu = deterministic_two_fold_terms(
            row_start=FIXED_ROW_START,
            rows=FIXED_ROW_CHUNK,
            in_features=int(codes.shape[1]),
            device=torch.device("cpu"),
        )
        geometry = {
            "module": FIXED_MODULE,
            "row_start": FIXED_ROW_START,
            "row_chunk": FIXED_ROW_CHUNK,
            "codes_shape": list(codes.shape),
            "scales_shape": list(scales.shape),
            "zeros_shape": list(zeros.shape),
            "terms_shape": list(terms_cpu.shape),
        }
        if args.preflight_only:
            result = {
                "protocol": PROTOCOL,
                "status": "preflight_passed",
                "created_at_utc": utc_now(),
                **context,
                "cuda_accessed": False,
                "hashes": {**hashes, "loaded_index_path": str(index_path), "loaded_shard_path": str(shard_path)},
                "geometry": geometry,
                "materialized_pairs0": True,
                "audit_not_accessed": True,
                "model_not_loaded": True,
                "not_scientific_result": True,
            }
            result["result_sha256"] = json_sha256(result)
            write_json_no_overwrite(output, result)
            return result
        cuda_info = require_single_cuda2()
        device = torch.device("cuda:0")
        phase = "cuda_oracle"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        before_allocated = torch.cuda.memory_allocated(device)
        before_reserved = torch.cuda.memory_reserved(device)
        warmup_result, warmup_wall = run_once(codes=codes, scales=scales, zeros=zeros, fold_terms=terms_cpu, device=device)
        timed = []
        last_result = warmup_result
        for _repeat in range(TIMED_REPEATS):
            last_result, wall = run_once(codes=codes, scales=scales, zeros=zeros, fold_terms=terms_cpu, device=device)
            timed.append(wall)
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        after_allocated = torch.cuda.memory_allocated(device)
        after_reserved = torch.cuda.memory_reserved(device)
        phase = "exactness"
        exactness: dict[str, Any] = {}
        for strict_safe in (True, False):
            subset_codes = codes[:2, : 3 * GROUP_SIZE].contiguous()
            subset_zeros = zeros[:2, :3].contiguous()
            subset_scales = scales[:2, :3].contiguous()
            subset_terms = terms_cpu[:, :2, : 3 * GROUP_SIZE].contiguous()
            cuda_subset = batched_w3_g128_row_chunk_oracle(
                module_name=FIXED_MODULE,
                row_start=FIXED_ROW_START,
                codes=subset_codes.to(device),
                scales=subset_scales.to(device),
                zeros=subset_zeros.to(device),
                fold_terms=subset_terms.to(device),
                strict_safe=strict_safe,
            )
            torch.cuda.synchronize()
            cpu_subset = cpu_exact_rows(
                module_name=FIXED_MODULE,
                row_start=FIXED_ROW_START,
                codes=subset_codes,
                scales=subset_scales,
                zeros=subset_zeros,
                fold_terms=subset_terms,
                groups=range(3),
                strict_safe=strict_safe,
            )
            comparison = compare_roots(list(cuda_subset["row_roots"]), cpu_subset)
            if not comparison["passed"]:
                raise AssertionError(f"CUDA vs CPU exactness failed strict_safe={strict_safe}: {comparison}")
            exactness[f"strict_safe_{str(strict_safe).lower()}"] = comparison
        result = {
            "protocol": PROTOCOL,
            "status": "passed",
            "created_at_utc": utc_now(),
            **context,
            "cuda_gate": cuda_info,
            "hashes": {**hashes, "loaded_index_path": str(index_path), "loaded_shard_path": str(shard_path)},
            "geometry": geometry,
            "warmup": {"repeats": WARMUP_REPEATS, "wall_seconds": warmup_wall, "not_in_median": True},
            "timed_repeats": timed,
            "median_wall_seconds": statistics.median(timed),
            "memory": {
                "before_allocated_bytes": int(before_allocated),
                "before_reserved_bytes": int(before_reserved),
                "after_allocated_bytes": int(after_allocated),
                "after_reserved_bytes": int(after_reserved),
                "peak_allocated_bytes": int(peak_allocated),
                "peak_reserved_bytes": int(peak_reserved),
                "incremental_peak_allocated_bytes": int(max(0, peak_allocated - before_allocated)),
                "incremental_peak_reserved_bytes": int(max(0, peak_reserved - before_reserved)),
            },
            "oracle_stats": dict(last_result["stats"]),
            "exactness": exactness,
            "materialized_pairs0": int(last_result["stats"].get("materialized_pairs", -1)) == 0,
            "audit_not_accessed": True,
            "model_not_loaded": True,
            "not_scientific_result": True,
        }
        result["result_sha256"] = json_sha256(result)
        write_json_no_overwrite(output, result)
        return result
    except BaseException as error:
        write_failure(output, phase=phase, error=error, context={"model_dir": str(args.model_dir)})
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fixed CIRO single-module CUDA oracle microbenchmark")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-core-sha256", required=True)
    parser.add_argument("--expected-canonical-core-sha256", required=True)
    parser.add_argument("--expected-loader-sha256", required=True)
    parser.add_argument("--expected-model-index-sha256", required=True)
    parser.add_argument("--expected-shard-sha256", required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
