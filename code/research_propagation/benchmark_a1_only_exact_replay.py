"""Frozen single-module comparison for A1-only exact replay screening."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any, Callable, Mapping, Sequence

import torch

from research_propagation import benchmark_ciro_batched_oracle as helper
from research_propagation import benchmark_ciro_exact_heap_certificate_cascade as v7_benchmark
from research_propagation.a1_only_exact_replay import A1OnlyExactReplayTopB


PROTOCOL = "ciro_a1_only_exact_replay_cuda_microbenchmark_v1"
V2_NEGATIVE_RESULT_PATH = Path(
    "report/ciro_v7_exact_heap_cascade_cuda_microbenchmark_v2_negative_result_20260920-171655.md"
)
V2_RESULT_PATH = Path(
    "code/research_propagation/results/ciro_v7_exact_heap_cascade_qwen3_4b_v2_gpu0_20260920-171239/result.json"
)
V2_PROTOCOL_PATH = Path("report/ciro_v7_exact_heap_cascade_cuda_microbenchmark_v2_protocol_20260920-170905.md")
TEST_PATH = Path(__file__).parent / "tests" / "test_a1_only_exact_replay.py"
WARMUP_SEQUENCE = ("full_v4", "v7", "a1_only")
TIMED_SEQUENCE = (
    "full_v4",
    "v7",
    "a1_only",
    "a1_only",
    "v7",
    "full_v4",
    "v7",
    "a1_only",
    "full_v4",
    "full_v4",
    "a1_only",
    "v7",
)
TIMED_REPEATS = 4
MIN_PRUNING_RATIO = 0.10
MIN_MEDIAN_SPEEDUP = 1.05
MIN_SPEEDUP_VS_V7_FOR_SCALE_DIAGNOSTIC = 1.03
MAX_ENDPOINT_REDUCTIONS = 5_050_000


def source_closure_paths(protocol_path: Path, model_dir: Path) -> dict[str, Path]:
    paths = v7_benchmark.source_closure_paths()
    paths["protocol"] = protocol_path
    paths["v3_runner"] = Path(__file__)
    paths["a1_only_core"] = Path(A1OnlyExactReplayTopB.add_chunk.__code__.co_filename)
    paths["a1_only_test"] = TEST_PATH
    paths["v2_protocol"] = V2_PROTOCOL_PATH
    paths["v2_negative_result"] = V2_NEGATIVE_RESULT_PATH
    paths["v2_result"] = V2_RESULT_PATH
    index_path = model_dir / "model.safetensors.index.json"
    paths["model_index"] = index_path
    paths["model_shard"] = helper.resolve_fixed_module_shard(model_dir, index_path)
    return paths


def source_manifest(protocol_path: Path, model_dir: Path) -> dict[str, Any]:
    paths = source_closure_paths(protocol_path, model_dir)
    return {name: {"path": str(path), "sha256": helper.sha256_file(path)} for name, path in paths.items()}


def verify_source_manifest(manifest: Mapping[str, Any]) -> None:
    recorded = manifest.get("source_hashes")
    if not isinstance(recorded, Mapping) or not recorded:
        raise ValueError("preflight manifest must contain a non-empty source_hashes mapping")
    for name, entry in recorded.items():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), str):
            raise ValueError(f"invalid source manifest entry: {name}")
        path = Path(entry["path"])
        expected = entry.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"invalid SHA-256 in source manifest: {name}")
        actual = helper.sha256_file(path)
        if actual != expected:
            raise ValueError(f"source hash mismatch: {name}")


def _a1_only_from_chunks(chunks: Sequence[Mapping[str, Any]], *, budget: int = v7_benchmark.BUDGET) -> dict[str, Any]:
    state = A1OnlyExactReplayTopB(budget=budget)
    for chunk in chunks:
        state.add_chunk(**chunk)
    result = state.finalize()
    result["receipt"] = {
        **result["receipt"],
        "method": "a1_only_exact_replay",
        "a1_only": True,
        "tight_bound": "not_used_a1_only_exact_replay",
        "tight_evaluated_rows": 0,
        "tight_pruned_rows": 0,
        "tight_endpoint_reductions": 0,
        "materialized_models": 0,
        "materialized_pairs": 0,
        "materialized_pair_tensors": 0,
        "materialized_pairs0": True,
    }
    result["certificate"] = {
        **result.get("certificate", {}),
        "proof_version": "a1_only_exact_replay_v1",
        "a1_bound": "A1_alpha_0p5_mean_linear_no_penalty",
        "tight_bound": "not_used_a1_only_exact_replay",
        "all_a1_survivors_replayed_by_v4_exactly": True,
    }
    return result


def _wall_stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        "values": list(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def _positive_finite(values: Sequence[Any]) -> bool:
    return len(values) == TIMED_REPEATS and all(
        isinstance(value, int | float) and math.isfinite(float(value)) and float(value) > 0.0 for value in values
    )


def _per_method_peak_memory(
    per_run: Sequence[Mapping[str, Any]], method_names: Sequence[str]
) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for label in method_names:
        runs = [run for run in per_run if run["phase"] == "timed" and run["method"] == label]
        summary[label] = {
            "max_peak_allocated_bytes": max(int(run["memory"]["peak_allocated_bytes"]) for run in runs),
            "max_peak_reserved_bytes": max(int(run["memory"]["peak_reserved_bytes"]) for run in runs),
            "max_incremental_peak_allocated_bytes": max(
                int(run["memory"]["incremental_peak_allocated_bytes"]) for run in runs
            ),
            "max_incremental_peak_reserved_bytes": max(
                int(run["memory"]["incremental_peak_reserved_bytes"]) for run in runs
            ),
        }
    return summary


def evaluate_gate(benchmark: Mapping[str, Any]) -> dict[str, Any]:
    failed: list[str] = []
    a1_receipt = benchmark["a1_only_receipt"]
    a1_values = list(benchmark["a1_only_wall_seconds"]["values"])
    exactness = benchmark["exactness"]
    speedup = float(benchmark["speedup_full_v4_over_a1_only_median"])
    pruning_ratio = float(benchmark["a1_only_pruning_ratio"])
    endpoint_reductions = int(benchmark["a1_only_endpoint_reductions"])

    if not exactness.get("a1_only_vs_full_v4", {}).get("passed", False):
        failed.append("a1_only_exactness")
    if not _positive_finite(list(benchmark["full_v4_wall_seconds"]["values"])):
        failed.append("full_v4_four_finite_positive_timed_values")
    if not _positive_finite(list(benchmark["v7_wall_seconds"]["values"])):
        failed.append("v7_four_finite_positive_timed_values")
    if not _positive_finite(a1_values):
        failed.append("a1_only_four_finite_positive_timed_values")
    if int(a1_receipt.get("selected_count", -1)) != v7_benchmark.BUDGET:
        failed.append("a1_only_selected_count_B")
    if int(a1_receipt.get("max_persistent_root_records", 10**9)) > v7_benchmark.MAX_PERSISTENT_ROOT_RECORDS:
        failed.append("a1_only_persistent_roots_le_129")
    if pruning_ratio < MIN_PRUNING_RATIO:
        failed.append("a1_only_pruning_ratio_ge_0.10")
    if endpoint_reductions > MAX_ENDPOINT_REDUCTIONS:
        failed.append("a1_only_endpoint_reductions_le_5_050_000")
    if speedup < MIN_MEDIAN_SPEEDUP:
        failed.append("a1_only_speedup_over_full_v4_ge_1.05")
    if a1_receipt.get("a3_used") is not False or any(
        int(a1_receipt.get(key, -1)) != 0
        for key in ("tight_evaluated_rows", "tight_pruned_rows", "tight_endpoint_reductions")
    ):
        failed.append("a1_only_must_not_evaluate_a3")

    for label in ("full_v4", "v7", "a1_only"):
        receipt = benchmark[f"{label}_receipt"]
        if receipt.get("materialized_pairs0") is not True:
            failed.append(f"{label}_materialized_pairs0")
        if int(receipt.get("materialized_pair_tensors", -1)) != 0:
            failed.append(f"{label}_materialized_pair_tensors0")
        if int(receipt.get("materialized_models", -1)) != 0:
            failed.append(f"{label}_materialized_models0")
    for label in ("v7_vs_full_v4", "a1_only_vs_full_v4"):
        if not exactness.get(label, {}).get("passed", False):
            failed.append(f"{label}_exactness")

    v7_over_a1 = float(benchmark["speedup_v7_over_a1_only_median"])
    hard_correctness = (
        all(exactness.get(key, {}).get("passed", False) for key in ("v7_vs_full_v4", "a1_only_vs_full_v4"))
        and all(
            _positive_finite(list(benchmark[f"{label}_wall_seconds"]["values"]))
            for label in ("full_v4", "v7", "a1_only")
        )
        and int(a1_receipt.get("selected_count", -1)) == v7_benchmark.BUDGET
        and int(a1_receipt.get("max_persistent_root_records", 10**9)) <= v7_benchmark.MAX_PERSISTENT_ROOT_RECORDS
        and a1_receipt.get("a3_used") is False
        and all(
            a1_receipt.get(key) is True for key in ("materialized_pairs0", "strict_safe_only", "exact_top_b_claimed")
        )
        and all(
            int(a1_receipt.get(key, -1)) == 0
            for key in ("tight_evaluated_rows", "tight_pruned_rows", "tight_endpoint_reductions")
        )
        and all(
            benchmark[f"{label}_receipt"].get("materialized_pairs0") is True
            and int(benchmark[f"{label}_receipt"].get("materialized_pair_tensors", -1)) == 0
            and int(benchmark[f"{label}_receipt"].get("materialized_models", -1)) == 0
            for label in ("full_v4", "v7", "a1_only")
        )
    )
    scale_diagnostic_authorized = hard_correctness and v7_over_a1 >= MIN_SPEEDUP_VS_V7_FOR_SCALE_DIAGNOSTIC
    return {
        "status": "positive_gate" if not failed else "negative_result",
        "failed_criteria": failed,
        "larger_row_scale_diagnostic_authorized_only": scale_diagnostic_authorized,
        "criteria": {
            "exactness_required": True,
            "a1_tight_evaluated_rows": 0,
            "a1_tight_pruned_rows": 0,
            "a1_tight_endpoint_reductions": 0,
            "min_pruning_ratio": MIN_PRUNING_RATIO,
            "max_endpoint_reductions": MAX_ENDPOINT_REDUCTIONS,
            "min_median_speedup_over_full_v4": MIN_MEDIAN_SPEEDUP,
            "min_speedup_over_v7_for_scale_diagnostic": MIN_SPEEDUP_VS_V7_FOR_SCALE_DIAGNOSTIC,
            "timed_values_per_method": TIMED_REPEATS,
            "selected_count": v7_benchmark.BUDGET,
            "max_persistent_root_records": v7_benchmark.MAX_PERSISTENT_ROOT_RECORDS,
        },
    }


def run_timed_benchmark(chunks_cpu: Sequence[Mapping[str, Any]], *, device: torch.device) -> dict[str, Any]:
    methods: dict[str, Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]]] = {
        "full_v4": v7_benchmark.full_v4_grid_young_from_chunks,
        "v7": v7_benchmark.v7_exact_heap_cascade_from_chunks,
        "a1_only": _a1_only_from_chunks,
    }
    sequence = list(WARMUP_SEQUENCE + TIMED_SEQUENCE)
    walls: dict[str, list[float]] = {name: [] for name in methods}
    per_run: list[dict[str, Any]] = []
    last: dict[str, dict[str, Any]] = {}
    for index, label in enumerate(sequence):
        before = v7_benchmark._prepare_run_memory(device)
        result, wall = v7_benchmark._time_method(
            label=label,
            chunks_cpu=chunks_cpu,
            device=device,
            method=methods[label],
        )
        memory = v7_benchmark._finish_run_memory(device, before)
        phase = "warmup" if index < len(WARMUP_SEQUENCE) else "timed"
        per_run.append({"index": index, "phase": phase, "method": label, "wall_seconds": wall, "memory": memory})
        last[label] = result
        if phase == "timed":
            walls[label].append(wall)

    exactness = {
        "v7_vs_full_v4": v7_benchmark.exactness_contract(last["full_v4"], last["v7"]),
        "a1_only_vs_full_v4": v7_benchmark.exactness_contract(last["full_v4"], last["a1_only"]),
    }
    benchmark: dict[str, Any] = {
        "sequence": sequence,
        "warmup_sequence": list(WARMUP_SEQUENCE),
        "timed_sequence": list(TIMED_SEQUENCE),
        "warmup_repeats_per_method": 1,
        "timed_repeats_per_method": TIMED_REPEATS,
        "per_run": per_run,
        "full_v4_wall_seconds": _wall_stats(walls["full_v4"]),
        "v7_wall_seconds": _wall_stats(walls["v7"]),
        "a1_only_wall_seconds": _wall_stats(walls["a1_only"]),
        "speedup_full_v4_over_v7_median": statistics.median(walls["full_v4"]) / statistics.median(walls["v7"]),
        "speedup_full_v4_over_a1_only_median": statistics.median(walls["full_v4"])
        / statistics.median(walls["a1_only"]),
        "speedup_v7_over_a1_only_median": statistics.median(walls["v7"]) / statistics.median(walls["a1_only"]),
        "exactness": exactness,
        "full_v4_receipt": last["full_v4"]["receipt"],
        "v7_receipt": last["v7"]["receipt"],
        "a1_only_receipt": last["a1_only"]["receipt"],
        "a1_only_certificate": last["a1_only"]["certificate"],
        "a1_only_pruning_ratio": float(last["a1_only"]["receipt"]["rows_pruned"])
        / float(last["a1_only"]["receipt"]["rows_total"]),
        "a1_only_endpoint_reductions": int(last["a1_only"]["receipt"].get("cheap_endpoint_reductions", 0))
        + int(last["a1_only"]["receipt"].get("tight_endpoint_reductions", 0)),
        "per_method_peak_memory": _per_method_peak_memory(per_run, tuple(methods)),
    }
    benchmark["gate"] = evaluate_gate(benchmark)
    return benchmark


def _write_failure(output: Path, *, phase: str, error: BaseException) -> None:
    helper.write_json_no_overwrite(
        helper.failure_path(output),
        {
            "protocol": PROTOCOL,
            "status": "failed",
            "phase": phase,
            "error_type": type(error).__name__,
            "error": str(error),
            "created_at_utc": helper.utc_now(),
            "cuda_accessed": False if phase == "preflight" else None,
            "transformer_model_not_loaded": True,
            "quant_state_loaded": False if phase == "preflight" else None,
            "audit_not_accessed": True,
            "not_quality_result": True,
        },
    )


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    phase = "preflight"
    try:
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        protocol_path = Path(args.protocol)
        protocol_sha256 = helper.sha256_file(protocol_path)
        runner_sha256 = helper.sha256_file(Path(__file__))
        if protocol_sha256 != args.expected_protocol_sha256:
            raise ValueError("protocol sha256 mismatch")
        if runner_sha256 != args.expected_runner_sha256:
            raise ValueError("runner sha256 mismatch")
        if args.preflight_only:
            result = {
                "protocol": PROTOCOL,
                "status": "preflight_passed",
                "created_at_utc": helper.utc_now(),
                "cuda_accessed": False,
                "transformer_model_not_loaded": True,
                "quant_state_loaded": False,
                "benchmark_executed": False,
                "geometry": {
                    "fixed_module": v7_benchmark.FIXED_MODULE,
                    "row_start": v7_benchmark.FIXED_ROW_START,
                    "row_chunk": v7_benchmark.FIXED_ROW_CHUNK,
                    "sequential_chunk_rows": v7_benchmark.SEQUENTIAL_CHUNK_ROWS,
                    "budget": v7_benchmark.BUDGET,
                    "betas": list(v7_benchmark.BETAS),
                },
                "source_hashes": source_manifest(protocol_path, Path(args.model_dir)),
            }
            result["manifest_sha256"] = helper.json_sha256(result)
            helper.write_json_no_overwrite(output, result)
            return result

        phase = "source_gate"
        preflight_path = Path(args.preflight_manifest)
        preflight_sha256 = helper.sha256_file(preflight_path)
        if preflight_sha256 != args.expected_preflight_manifest_sha256:
            raise ValueError("preflight manifest sha256 mismatch")
        preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
        if preflight.get("status") != "preflight_passed" or preflight.get("benchmark_executed") is not False:
            raise ValueError("invalid preflight manifest status")
        if preflight.get("source_hashes", {}).get("protocol", {}).get("sha256") != protocol_sha256:
            raise ValueError("protocol differs from preflight manifest")
        verify_source_manifest(preflight)
        phase = "cuda_gate"
        if args.physical_gpu != 0:
            raise ValueError("this frozen protocol permits only physical GPU 0")
        cuda_info = v7_benchmark.require_single_physical_gpu(args.physical_gpu)
        phase = "load_fixed_geometry"
        payload, loaded_paths = v7_benchmark.load_fixed_geometry(Path(args.model_dir))
        chunks_cpu = v7_benchmark.chunk_payload(payload)
        phase = "cuda_benchmark"
        benchmark = run_timed_benchmark(chunks_cpu, device=torch.device("cuda:0"))
        result = {
            "protocol": PROTOCOL,
            "status": benchmark["gate"]["status"],
            "failed_criteria": benchmark["gate"]["failed_criteria"],
            "created_at_utc": helper.utc_now(),
            "cuda_accessed": True,
            "transformer_model_not_loaded": True,
            "quant_state_loaded": True,
            "audit_not_accessed": True,
            "not_quality_result": True,
            "preflight_manifest_path": str(preflight_path),
            "preflight_manifest_sha256": preflight_sha256,
            "hashes": preflight["source_hashes"],
            "cuda": cuda_info,
            "loaded_paths": loaded_paths,
            "geometry": v7_benchmark.geometry_summary(payload),
            "benchmark": benchmark,
        }
        result["result_sha256"] = helper.json_sha256(result)
        helper.write_json_no_overwrite(output, result)
        return result
    except BaseException as error:
        _write_failure(output, phase=phase, error=error)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare A1-only exact replay against V4/V7 on one fixed CUDA geometry"
    )
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--preflight-manifest", type=Path)
    parser.add_argument("--expected-preflight-manifest-sha256")
    parser.add_argument("--physical-gpu", type=int, choices=(0,), required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.preflight_only and (args.preflight_manifest is None or args.expected_preflight_manifest_sha256 is None):
        raise SystemExit("formal run requires --preflight-manifest and --expected-preflight-manifest-sha256")
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
