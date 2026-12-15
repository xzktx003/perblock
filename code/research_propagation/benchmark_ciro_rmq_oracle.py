"""Single-module CUDA microbenchmark for the CIRO RMQ batched oracle."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
import time
from typing import Any, Mapping

import torch

from research_propagation import benchmark_ciro_batched_oracle as helper
from research_propagation.certified_implicit_root_oracle import exact_row_group_oracle
from research_propagation.collect_ciro_full_root_rmq import batched_w3_g128_row_chunk_oracle_rmq
from research_propagation.collect_ciro_full_root_streaming import batched_w3_g128_row_chunk_oracle
from research_propagation.evaluate_ciro_real_geometry_gate import load_quant_state


PROTOCOL = "ciro_rmq_oracle_single_module_microbenchmark_v1"
FIXED_MODULE = helper.FIXED_MODULE
FIXED_ROW_START = helper.FIXED_ROW_START
FIXED_ROW_CHUNK = helper.FIXED_ROW_CHUNK
WARMUP_REPEATS = helper.WARMUP_REPEATS
TIMED_REPEATS = helper.TIMED_REPEATS
GROUP_SIZE = helper.GROUP_SIZE


def write_failure(output: Path, *, phase: str, error: BaseException, context: Mapping[str, Any] | None = None) -> None:
    payload = {
        "protocol": PROTOCOL,
        "status": "failed",
        "phase": phase,
        "error_type": type(error).__name__,
        "error": str(error),
        "created_at_utc": helper.utc_now(),
        "model_not_loaded": True,
        "audit_not_accessed": True,
        "materialized_pairs0": True,
        "not_scientific_result": True,
        "context": dict(context or {}),
    }
    helper.write_json_no_overwrite(helper.failure_path(output), payload)


def expected_hash_gate(
    *,
    model_dir: Path,
    protocol_path: Path,
    expected_protocol_sha256: str,
    expected_runner_sha256: str,
    expected_rmq_core_sha256: str,
    expected_old_shared_core_sha256: str,
    expected_canonical_core_sha256: str,
    expected_loader_sha256: str,
    expected_helper_sha256: str,
    expected_model_index_sha256: str,
    expected_shard_sha256: str,
) -> dict[str, Any]:
    runner_path = Path(__file__)
    rmq_core_path = Path(batched_w3_g128_row_chunk_oracle_rmq.__code__.co_filename)
    old_shared_core_path = Path(batched_w3_g128_row_chunk_oracle.__code__.co_filename)
    canonical_core_path = Path(exact_row_group_oracle.__code__.co_filename)
    loader_path = Path(load_quant_state.__code__.co_filename)
    helper_path = Path(helper.sha256_file.__code__.co_filename)
    hashes = helper.expected_hash_gate(
        model_dir=model_dir,
        protocol_path=protocol_path,
        expected_protocol_sha256=expected_protocol_sha256,
        expected_runner_sha256=expected_runner_sha256,
        expected_core_sha256=expected_rmq_core_sha256,
        expected_canonical_core_sha256=expected_canonical_core_sha256,
        expected_loader_sha256=expected_loader_sha256,
        expected_model_index_sha256=expected_model_index_sha256,
        expected_shard_sha256=expected_shard_sha256,
        runner_path=runner_path,
        core_path=rmq_core_path,
        canonical_core_path=canonical_core_path,
        loader_path=loader_path,
    )
    old_shared_sha = helper.sha256_file(old_shared_core_path)
    helper_sha = helper.sha256_file(helper_path)
    if old_shared_sha != expected_old_shared_core_sha256:
        raise ValueError("old shared batched core sha256 mismatch")
    if helper_sha != expected_helper_sha256:
        raise ValueError("benchmark helper sha256 mismatch")
    hashes.update(
        {
            "rmq_core_path": str(rmq_core_path),
            "rmq_core_sha256": hashes.pop("core_sha256"),
            "old_shared_core_path": str(old_shared_core_path),
            "old_shared_core_sha256": old_shared_sha,
            "helper_path": str(helper_path),
            "helper_sha256": helper_sha,
        }
    )
    return hashes


def run_once(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    fold_terms: torch.Tensor,
    device: torch.device,
) -> tuple[Mapping[str, Any], float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = batched_w3_g128_row_chunk_oracle_rmq(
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


def _geometry_payload(codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor, terms_cpu: torch.Tensor) -> dict[str, Any]:
    return {
        "module": FIXED_MODULE,
        "row_start": FIXED_ROW_START,
        "row_chunk": FIXED_ROW_CHUNK,
        "codes_shape": list(codes.shape),
        "scales_shape": list(scales.shape),
        "zeros_shape": list(zeros.shape),
        "terms_shape": list(terms_cpu.shape),
    }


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
        hashes = expected_hash_gate(
            model_dir=Path(args.model_dir),
            protocol_path=Path(args.protocol),
            expected_protocol_sha256=args.expected_protocol_sha256,
            expected_runner_sha256=args.expected_runner_sha256,
            expected_rmq_core_sha256=args.expected_rmq_core_sha256,
            expected_old_shared_core_sha256=args.expected_old_shared_core_sha256,
            expected_canonical_core_sha256=args.expected_canonical_core_sha256,
            expected_loader_sha256=args.expected_loader_sha256,
            expected_helper_sha256=args.expected_helper_sha256,
            expected_model_index_sha256=args.expected_model_index_sha256,
            expected_shard_sha256=args.expected_shard_sha256,
        )
        phase = "load_quant_state"
        codes_all, zeros_all, scales_all, index_path, shard_path = load_quant_state(Path(args.model_dir), FIXED_MODULE)
        if codes_all.shape[0] < FIXED_ROW_CHUNK:
            raise ValueError("fixed module does not contain the required row_chunk")
        codes = codes_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        zeros = zeros_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        scales = scales_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
        terms_cpu = helper.deterministic_two_fold_terms(
            row_start=FIXED_ROW_START,
            rows=FIXED_ROW_CHUNK,
            in_features=int(codes.shape[1]),
            device=torch.device("cpu"),
        )
        geometry = _geometry_payload(codes, scales, zeros, terms_cpu)
        base_payload = {
            "protocol": PROTOCOL,
            "created_at_utc": helper.utc_now(),
            **context,
            "hashes": {**hashes, "loaded_index_path": str(index_path), "loaded_shard_path": str(shard_path)},
            "geometry": geometry,
            "audit_not_accessed": True,
            "model_not_loaded": True,
            "not_scientific_result": True,
        }
        if args.preflight_only:
            result = {
                **base_payload,
                "status": "preflight_passed",
                "cuda_accessed": False,
                "materialized_pairs0": True,
            }
            result["result_sha256"] = helper.json_sha256(result)
            helper.write_json_no_overwrite(output, result)
            return result
        cuda_info = helper.require_single_cuda2()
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
            cuda_subset = batched_w3_g128_row_chunk_oracle_rmq(
                module_name=FIXED_MODULE,
                row_start=FIXED_ROW_START,
                codes=subset_codes.to(device),
                scales=subset_scales.to(device),
                zeros=subset_zeros.to(device),
                fold_terms=subset_terms.to(device),
                strict_safe=strict_safe,
            )
            torch.cuda.synchronize()
            cpu_subset = helper.cpu_exact_rows(
                module_name=FIXED_MODULE,
                row_start=FIXED_ROW_START,
                codes=subset_codes,
                scales=subset_scales,
                zeros=subset_zeros,
                fold_terms=subset_terms,
                groups=range(3),
                strict_safe=strict_safe,
            )
            comparison = helper.compare_roots(list(cuda_subset["row_roots"]), cpu_subset)
            if not comparison["passed"]:
                raise AssertionError(f"CUDA vs CPU RMQ exactness failed strict_safe={strict_safe}: {comparison}")
            exactness[f"strict_safe_{str(strict_safe).lower()}"] = comparison
        result = {
            **base_payload,
            "status": "passed",
            "cuda_gate": cuda_info,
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
        }
        result["result_sha256"] = helper.json_sha256(result)
        helper.write_json_no_overwrite(output, result)
        return result
    except BaseException as error:
        write_failure(output, phase=phase, error=error, context={"model_dir": str(args.model_dir)})
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fixed CIRO RMQ single-module CUDA oracle microbenchmark")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-rmq-core-sha256", required=True)
    parser.add_argument("--expected-old-shared-core-sha256", required=True)
    parser.add_argument("--expected-canonical-core-sha256", required=True)
    parser.add_argument("--expected-loader-sha256", required=True)
    parser.add_argument("--expected-helper-sha256", required=True)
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
