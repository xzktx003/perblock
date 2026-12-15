"""Single-module CIRO-V7 exact-heap cascade CUDA microbenchmark runner.

This runner benchmarks full V4 Grid-Young row-root selection against V7 on one
fixed Qwen3-4B AutoRound W3/G128 ``down_proj`` geometry.  Preflight mode only
checks hashes/configuration: it never touches CUDA, loads quant tensors, or
loads a Transformer model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from research_propagation import benchmark_ciro_batched_oracle as helper
from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.certified_curvature_damped_root_oracle import CurvatureRootPair
from research_propagation.certified_implicit_root_oracle import exact_row_group_oracle
from research_propagation.collect_ciro_curvature_rmq import batched_curvature_w3_g128_row_chunk_oracle_rmq
from research_propagation.collect_ciro_exact_heap_certificate_cascade import ExactHeapCertificateCascadeTopB
from research_propagation.collect_ciro_full_root_rmq import batched_w3_g128_row_chunk_oracle_rmq as full_root_rmq_oracle
from research_propagation.collect_ciro_full_root_streaming import batched_w3_g128_row_chunk_oracle as full_root_streaming_oracle
from research_propagation.collect_ciro_grid_young_rmq import (
    GROUP_SIZE,
    batched_grid_young_w3_g128_row_chunk_oracle_rmq,
)
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.evaluate_ciro_real_geometry_gate import load_quant_state
from research_propagation.select_activation_quotient_code_transport import bf16_code_delta
from research_propagation.streaming_curvature_topb import StreamingCurvatureTopB


PROTOCOL = "ciro_v7_exact_heap_cascade_single_module_cuda_microbenchmark_v2"
FIXED_MODULE = "model.layers.18.mlp.down_proj"
FIXED_ROW_START = 0
FIXED_ROW_CHUNK = 256
SEQUENTIAL_CHUNK_ROWS = 64
BUDGET = 128
BETAS = (0.02, 0.02)
WARMUP_REPEATS = 1
TIMED_REPEATS = 4
WARMUP_SEQUENCE = ("full_v4", "v7")
TIMED_SEQUENCE = ("full_v4", "v7", "v7", "full_v4", "full_v4", "v7", "v7", "full_v4")
MIN_PRUNING_RATIO = 0.10
MIN_MEDIAN_SPEEDUP = 1.05
MAX_ENDPOINT_REDUCTIONS = 5_050_000
MAX_PERSISTENT_ROOT_RECORDS = BUDGET + 1
V5_NEGATIVE_RESULT_PATH = Path("report/ciro_v5_witness_pruning_cuda_microbenchmark_negative_result_20260915-233338.md")


def source_closure_paths() -> dict[str, Path]:
    return {
        "protocol": Path("__protocol_placeholder__"),
        "runner": Path(__file__),
        "v7_core": Path(ExactHeapCertificateCascadeTopB.add_chunk.__code__.co_filename),
        "v4_grid_young_core": Path(batched_grid_young_w3_g128_row_chunk_oracle_rmq.__code__.co_filename),
        "streaming_selector": Path(StreamingCurvatureTopB.add_chunk.__code__.co_filename),
        "loader": Path(load_quant_state.__code__.co_filename),
        "dependency_helper": Path(helper.sha256_file.__code__.co_filename),
        "collect_ciro_curvature_rmq": Path(batched_curvature_w3_g128_row_chunk_oracle_rmq.__code__.co_filename),
        "collect_ciro_full_root_streaming": Path(full_root_streaming_oracle.__code__.co_filename),
        "collect_ciro_full_root_rmq": Path(full_root_rmq_oracle.__code__.co_filename),
        "certified_implicit_root_oracle": Path(exact_row_group_oracle.__code__.co_filename),
        "select_activation_quotient_code_transport": Path(bf16_code_delta.__code__.co_filename),
        "certified_curvature_damped_root_oracle": Path(CurvatureRootPair.to_dict.__code__.co_filename),
        "anchor_code_repair": Path(unpack_weight_codes.__code__.co_filename),
        "compose_gptq_blocks": Path(_unpack_zero_codes.__code__.co_filename),
        "v5_negative_result": V5_NEGATIVE_RESULT_PATH,
    }


@dataclass(frozen=True)
class GeometryPayload:
    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    fold_terms: torch.Tensor
    fold_energies: torch.Tensor


def deterministic_two_fold_terms_and_energies(
    *,
    row_start: int,
    rows: int,
    in_features: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic, seed-free synthetic calibration tensors for fixed geometry."""

    row_ids = torch.arange(row_start, row_start + rows, dtype=torch.float64, device=device).view(rows, 1)
    cols = torch.arange(in_features, dtype=torch.float64, device=device).view(1, in_features)
    phase = cols + (row_ids + 1.0) * 0.6180339887498949
    fold0 = torch.sin(phase * 0.17320508075688773) + 0.25 * torch.cos(phase * 0.071)
    fold1 = torch.cos(phase * 0.131) - 0.20 * torch.sin(phase * 0.097)
    energy0 = 0.05 + 0.02 * torch.square(torch.sin(phase * 0.037))
    energy1 = 0.05 + 0.02 * torch.square(torch.cos(phase * 0.041))
    return torch.stack([fold0, fold1], dim=0).float(), torch.stack([energy0, energy1], dim=0).float()


def chunk_payload(payload: GeometryPayload, *, chunk_rows: int = SEQUENTIAL_CHUNK_ROWS) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    rows = int(payload.codes.shape[0])
    for local_start in range(0, rows, chunk_rows):
        local_stop = min(rows, local_start + chunk_rows)
        chunks.append(
            {
                "module_name": FIXED_MODULE,
                "physical_module_id": 0,
                "row_start": FIXED_ROW_START + local_start,
                "codes": payload.codes[local_start:local_stop],
                "scales": payload.scales[local_start:local_stop],
                "zeros": payload.zeros[local_start:local_stop],
                "fold_terms": payload.fold_terms[:, local_start:local_stop, :],
                "fold_energies": payload.fold_energies[:, local_start:local_stop, :],
                "betas": BETAS,
                "strict_safe": True,
            }
        )
    return chunks


def full_v4_grid_young_from_chunks(chunks: Sequence[Mapping[str, Any]], *, budget: int = BUDGET) -> dict[str, Any]:
    """Run full V4: exact row roots for every row, then deterministic top-B+1."""

    selector = StreamingCurvatureTopB(budget=budget)
    logical_rmq_rows = 0
    tensor_sort_calls = 0
    queries = 0
    for chunk in chunks:
        result = batched_grid_young_w3_g128_row_chunk_oracle_rmq(
            module_name=str(chunk["module_name"]),
            row_start=int(chunk["row_start"]),
            codes=chunk["codes"],
            scales=chunk["scales"],
            zeros=chunk["zeros"],
            fold_terms=chunk["fold_terms"],
            fold_energies=chunk["fold_energies"],
            betas=chunk["betas"],
            strict_safe=True,
        )
        rows = int(chunk["codes"].shape[0])
        logical_rmq_rows += rows
        tensor_sort_calls += int(result["stats"].get("tensor_sort_calls", 0))
        queries += int(result["stats"].get("queries", 0))
        selector.add_chunk(
            module=str(chunk["module_name"]),
            row_start=int(chunk["row_start"]),
            row_stop=int(chunk["row_start"]) + rows,
            roots=result["row_roots"],
        )
    final = selector.finalize()
    final["receipt"] = {
        **final["receipt"],
        "method": "full_v4_grid_young",
        "logical_exact_rmq_rows": logical_rmq_rows,
        "logical_exact_rmq_tensor_sort_calls": tensor_sort_calls,
        "logical_exact_rmq_queries": queries,
        "materialized_models": 0,
        "materialized_pairs0": True,
        "materialized_pair_tensors": 0,
    }
    if final["receipt"]["threshold_B_plus_1"] is None:
        raise ValueError("full V4 underfill: B+1 threshold is required")
    return final


def v7_exact_heap_cascade_from_chunks(chunks: Sequence[Mapping[str, Any]], *, budget: int = BUDGET) -> dict[str, Any]:
    state = ExactHeapCertificateCascadeTopB(budget=budget)
    for chunk in chunks:
        state.add_chunk(**chunk)
    result = state.finalize()
    result["receipt"] = {
        **result["receipt"],
        "method": "v7_exact_heap_certificate_cascade",
        "materialized_models": 0,
        "materialized_pairs0": True,
    }
    return result


def exactness_contract(full_v4: Mapping[str, Any], v7: Mapping[str, Any]) -> dict[str, Any]:
    passed = (
        list(full_v4["selected_ids"]) == list(v7["selected_ids"])
        and list(full_v4["receipt"]["threshold_B"]) == list(v7["receipt"]["threshold_B"])
        and list(full_v4["receipt"]["threshold_B_plus_1"]) == list(v7["receipt"]["threshold_B_plus_1"])
    )
    payload = {
        "passed": passed,
        "selected_ids_match": list(full_v4["selected_ids"]) == list(v7["selected_ids"]),
        "threshold_B_match": list(full_v4["receipt"]["threshold_B"]) == list(v7["receipt"]["threshold_B"]),
        "threshold_B_plus_1_match": list(full_v4["receipt"]["threshold_B_plus_1"]) == list(v7["receipt"]["threshold_B_plus_1"]),
        "selected_count": len(full_v4["selected_ids"]),
        "threshold_B": list(full_v4["receipt"]["threshold_B"]),
        "threshold_B_plus_1": list(full_v4["receipt"]["threshold_B_plus_1"]),
    }
    if not passed:
        payload["full_v4_selected_ids"] = list(full_v4["selected_ids"])
        payload["v7_selected_ids"] = list(v7["selected_ids"])
    return payload


def require_exactness(full_v4: Mapping[str, Any], v7: Mapping[str, Any]) -> dict[str, Any]:
    contract = exactness_contract(full_v4, v7)
    if not contract["passed"]:
        raise RuntimeError(f"V7 exactness contract failed: {contract}")
    return contract


def _to_device_chunks(chunks: Sequence[Mapping[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    copied = []
    for chunk in chunks:
        copied.append(
            {
                **dict(chunk),
                "codes": chunk["codes"].to(device=device),
                "scales": chunk["scales"].to(device=device),
                "zeros": chunk["zeros"].to(device=device),
                "fold_terms": chunk["fold_terms"].to(device=device),
                "fold_energies": chunk["fold_energies"].to(device=device),
            }
        )
    return copied


def _time_method(
    *,
    label: str,
    chunks_cpu: Sequence[Mapping[str, Any]],
    device: torch.device,
    method: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    torch.cuda.synchronize()
    started = time.perf_counter()
    chunks_device = _to_device_chunks(chunks_cpu, device)
    result = method(chunks_device)
    torch.cuda.synchronize()
    receipt = result.get("receipt", {})
    if receipt.get("materialized_pairs0") is not True or receipt.get("materialized_models", 0) != 0:
        raise RuntimeError(f"{label} materialization contract failed")
    return result, time.perf_counter() - started


def _prepare_run_memory(device: torch.device) -> dict[str, int]:
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    return {
        "before_allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "before_reserved_bytes": int(torch.cuda.memory_reserved(device)),
    }


def _finish_run_memory(device: torch.device, before: Mapping[str, int]) -> dict[str, int]:
    torch.cuda.synchronize()
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    after_allocated = int(torch.cuda.memory_allocated(device))
    after_reserved = int(torch.cuda.memory_reserved(device))
    return {
        **dict(before),
        "after_allocated_bytes": after_allocated,
        "after_reserved_bytes": after_reserved,
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "incremental_peak_allocated_bytes": int(max(0, peak_allocated - int(before["before_allocated_bytes"]))),
        "incremental_peak_reserved_bytes": int(max(0, peak_reserved - int(before["before_reserved_bytes"]))),
    }


def run_timed_benchmark(chunks_cpu: Sequence[Mapping[str, Any]], *, device: torch.device) -> dict[str, Any]:
    sequence = list(WARMUP_SEQUENCE + TIMED_SEQUENCE)
    methods: dict[str, Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]]] = {
        "full_v4": full_v4_grid_young_from_chunks,
        "v7": v7_exact_heap_cascade_from_chunks,
    }
    walls: dict[str, list[float]] = {"full_v4": [], "v7": []}
    per_run: list[dict[str, Any]] = []
    last: dict[str, dict[str, Any]] = {}
    for index, label in enumerate(sequence):
        before = _prepare_run_memory(device)
        result, wall = _time_method(label=label, chunks_cpu=chunks_cpu, device=device, method=methods[label])
        memory = _finish_run_memory(device, before)
        phase = "warmup" if index < len(WARMUP_SEQUENCE) else "timed"
        per_run.append({"index": index, "phase": phase, "method": label, "wall_seconds": wall, "memory": memory})
        last[label] = result
        if phase == "timed":
            walls[label].append(wall)
    exactness = require_exactness(last["full_v4"], last["v7"])
    benchmark = {
        "sequence": sequence,
        "warmup_sequence": list(WARMUP_SEQUENCE),
        "timed_sequence": list(TIMED_SEQUENCE),
        "warmup_repeats": WARMUP_REPEATS,
        "timed_repeats": TIMED_REPEATS,
        "per_run": per_run,
        "full_v4_wall_seconds": _wall_stats(walls["full_v4"]),
        "v7_wall_seconds": _wall_stats(walls["v7"]),
        "speedup_full_v4_over_v7_median": statistics.median(walls["full_v4"]) / statistics.median(walls["v7"]),
        "exactness": exactness,
        "full_v4_receipt": last["full_v4"]["receipt"],
        "v7_receipt": last["v7"]["receipt"],
        "pruning_ratio": _pruning_ratio(last["v7"]["receipt"]),
        "v7_endpoint_reductions": _v7_endpoint_reductions(last["v7"]["receipt"]),
        "per_method_peak_memory": _per_method_peak_memory(per_run),
    }
    return {**benchmark, "gate": evaluate_microbenchmark_gate(benchmark)}


def _wall_stats(values: Sequence[float]) -> dict[str, Any]:
    return {
        "values": list(values),
        "median": statistics.median(values),
        "mean": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
    }


def _pruning_ratio(receipt: Mapping[str, Any]) -> float:
    total = int(receipt["rows_total"])
    return float(receipt["rows_pruned"]) / float(total) if total else 0.0


def _v7_endpoint_reductions(receipt: Mapping[str, Any]) -> int:
    return int(receipt.get("cheap_endpoint_reductions", 0)) + int(receipt.get("tight_endpoint_reductions", 0))


def _per_method_peak_memory(per_run: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for label in ("full_v4", "v7"):
        runs = [run for run in per_run if run["phase"] == "timed" and run["method"] == label]
        summary[label] = {
            "max_peak_allocated_bytes": max(int(run["memory"]["peak_allocated_bytes"]) for run in runs),
            "max_peak_reserved_bytes": max(int(run["memory"]["peak_reserved_bytes"]) for run in runs),
            "max_incremental_peak_allocated_bytes": max(int(run["memory"]["incremental_peak_allocated_bytes"]) for run in runs),
            "max_incremental_peak_reserved_bytes": max(int(run["memory"]["incremental_peak_reserved_bytes"]) for run in runs),
        }
    return summary


def _finite_positive_values(values: Sequence[Any], *, expected: int) -> bool:
    return len(values) == expected and all(
        isinstance(value, int | float) and torch.isfinite(torch.tensor(float(value))).item() and float(value) > 0.0
        for value in values
    )


def evaluate_microbenchmark_gate(benchmark: Mapping[str, Any]) -> dict[str, Any]:
    failed: list[str] = []
    full_values = list(benchmark["full_v4_wall_seconds"]["values"])
    v7_values = list(benchmark["v7_wall_seconds"]["values"])
    full_receipt = benchmark["full_v4_receipt"]
    v7_receipt = benchmark["v7_receipt"]
    exactness = benchmark["exactness"]
    speedup = float(benchmark["speedup_full_v4_over_v7_median"])
    pruning_ratio = float(benchmark["pruning_ratio"])
    endpoint_reductions = int(benchmark.get("v7_endpoint_reductions", _v7_endpoint_reductions(v7_receipt)))
    if not exactness.get("passed", False):
        failed.append("exactness")
    if not _finite_positive_values(full_values, expected=TIMED_REPEATS):
        failed.append("full_v4_four_finite_positive_timed_values")
    if not _finite_positive_values(v7_values, expected=TIMED_REPEATS):
        failed.append("v7_four_finite_positive_timed_values")
    if int(exactness.get("selected_count", -1)) != BUDGET:
        failed.append("selected_count_B")
    if list(full_receipt.get("threshold_B", [])) != list(v7_receipt.get("threshold_B", [])):
        failed.append("threshold_B")
    if list(full_receipt.get("threshold_B_plus_1", [])) != list(v7_receipt.get("threshold_B_plus_1", [])):
        failed.append("threshold_B_plus_1")
    if full_receipt.get("materialized_pairs0") is not True:
        failed.append("full_v4_materialized_pairs0")
    if v7_receipt.get("materialized_pairs0") is not True:
        failed.append("v7_materialized_pairs0")
    if int(full_receipt.get("materialized_models", -1)) != 0:
        failed.append("full_v4_materialized_models0")
    if int(v7_receipt.get("materialized_models", -1)) != 0:
        failed.append("v7_materialized_models0")
    if int(full_receipt.get("materialized_pair_tensors", -1)) != 0:
        failed.append("full_v4_materialized_pair_tensors0")
    if int(v7_receipt.get("materialized_pair_tensors", -1)) != 0:
        failed.append("v7_materialized_pair_tensors0")
    if int(v7_receipt.get("max_persistent_root_records", 10**9)) > MAX_PERSISTENT_ROOT_RECORDS:
        failed.append("persistent_roots_le_129")
    if pruning_ratio < MIN_PRUNING_RATIO:
        failed.append("pruning_ratio_ge_0.10")
    if endpoint_reductions > MAX_ENDPOINT_REDUCTIONS:
        failed.append("endpoint_reductions_le_5_050_000")
    if speedup < MIN_MEDIAN_SPEEDUP:
        failed.append("speedup_ge_1.05")
    return {
        "status": "positive_gate" if not failed else "negative_result",
        "failed_criteria": failed,
        "positive_authorizes_full_collector_implementation_only": not failed,
        "criteria": {
            "exactness_required": True,
            "min_pruning_ratio": MIN_PRUNING_RATIO,
            "max_endpoint_reductions": MAX_ENDPOINT_REDUCTIONS,
            "min_median_speedup": MIN_MEDIAN_SPEEDUP,
            "timed_values_per_method": TIMED_REPEATS,
            "selected_count": BUDGET,
            "full_v4_materialized_pairs0": True,
            "v7_materialized_pairs0": True,
            "full_v4_materialized_pair_tensors": 0,
            "v7_materialized_pair_tensors": 0,
            "full_v4_materialized_models": 0,
            "v7_materialized_models": 0,
            "max_persistent_root_records": MAX_PERSISTENT_ROOT_RECORDS,
        },
    }


def geometry_summary(payload: GeometryPayload) -> dict[str, Any]:
    return {
        "fixed_module": FIXED_MODULE,
        "row_start": FIXED_ROW_START,
        "row_chunk": FIXED_ROW_CHUNK,
        "sequential_chunk_rows": SEQUENTIAL_CHUNK_ROWS,
        "budget": BUDGET,
        "betas": list(BETAS),
        "codes_shape": list(payload.codes.shape),
        "scales_shape": list(payload.scales.shape),
        "zeros_shape": list(payload.zeros.shape),
        "fold_terms_shape": list(payload.fold_terms.shape),
        "fold_energies_shape": list(payload.fold_energies.shape),
    }


def require_single_physical_gpu(physical_gpu: int) -> dict[str, Any]:
    """Require exactly the requested physical GPU as the sole visible device."""

    if int(physical_gpu) != physical_gpu or physical_gpu < 0:
        raise ValueError("physical_gpu must be a non-negative integer")
    expected = str(int(physical_gpu))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != expected:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES must be exactly {expected!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    count = torch.cuda.device_count()
    if count != 1:
        raise RuntimeError("torch.cuda.device_count() must be exactly 1")
    return {
        "cuda_visible_devices": visible,
        "torch_cuda_device_count": count,
        "logical_device": "cuda:0",
        "physical_device": expected,
        "device_name": torch.cuda.get_device_name(0),
    }


def load_fixed_geometry(model_dir: Path) -> tuple[GeometryPayload, dict[str, str]]:
    codes_all, zeros_all, scales_all, index_path, shard_path = load_quant_state(model_dir, FIXED_MODULE)
    if codes_all.shape[0] < FIXED_ROW_START + FIXED_ROW_CHUNK:
        raise ValueError("fixed module does not contain the required row chunk")
    codes = codes_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
    zeros = zeros_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
    scales = scales_all[FIXED_ROW_START : FIXED_ROW_START + FIXED_ROW_CHUNK].contiguous()
    fold_terms, fold_energies = deterministic_two_fold_terms_and_energies(
        row_start=FIXED_ROW_START,
        rows=FIXED_ROW_CHUNK,
        in_features=int(codes.shape[1]),
        device=torch.device("cpu"),
    )
    return GeometryPayload(codes=codes, scales=scales, zeros=zeros, fold_terms=fold_terms, fold_energies=fold_energies), {
        "loaded_index_path": str(index_path),
        "loaded_shard_path": str(shard_path),
    }


def expected_hash_gate(
    *,
    model_dir: Path,
    protocol_path: Path,
    expected_protocol_sha256: str,
    expected_runner_sha256: str,
    expected_v7_core_sha256: str,
    expected_v4_core_sha256: str,
    expected_streaming_selector_sha256: str,
    expected_loader_sha256: str,
    expected_dependency_sha256: str,
    expected_collect_ciro_curvature_rmq_sha256: str,
    expected_collect_ciro_full_root_streaming_sha256: str,
    expected_collect_ciro_full_root_rmq_sha256: str,
    expected_certified_implicit_root_oracle_sha256: str,
    expected_select_activation_quotient_code_transport_sha256: str,
    expected_certified_curvature_damped_root_oracle_sha256: str,
    expected_anchor_code_repair_sha256: str,
    expected_compose_gptq_blocks_sha256: str,
    expected_v5_negative_result_sha256: str,
    expected_model_index_sha256: str,
    expected_shard_sha256: str,
) -> dict[str, Any]:
    sources = source_closure_paths()
    sources["protocol"] = protocol_path
    index_path = model_dir / "model.safetensors.index.json"
    shard_path = helper.resolve_fixed_module_shard(model_dir, index_path)
    checks = {
        "protocol_sha256": (protocol_path, expected_protocol_sha256, "protocol sha256 mismatch"),
        "runner_sha256": (sources["runner"], expected_runner_sha256, "runner source sha256 mismatch"),
        "v7_core_sha256": (sources["v7_core"], expected_v7_core_sha256, "V7 core source sha256 mismatch"),
        "v4_core_sha256": (sources["v4_grid_young_core"], expected_v4_core_sha256, "V4 core source sha256 mismatch"),
        "streaming_selector_sha256": (sources["streaming_selector"], expected_streaming_selector_sha256, "streaming selector source sha256 mismatch"),
        "loader_sha256": (sources["loader"], expected_loader_sha256, "quant-state loader source sha256 mismatch"),
        "dependency_sha256": (sources["dependency_helper"], expected_dependency_sha256, "dependency helper source sha256 mismatch"),
        "collect_ciro_curvature_rmq_sha256": (sources["collect_ciro_curvature_rmq"], expected_collect_ciro_curvature_rmq_sha256, "collect_ciro_curvature_rmq source sha256 mismatch"),
        "collect_ciro_full_root_streaming_sha256": (sources["collect_ciro_full_root_streaming"], expected_collect_ciro_full_root_streaming_sha256, "collect_ciro_full_root_streaming source sha256 mismatch"),
        "collect_ciro_full_root_rmq_sha256": (sources["collect_ciro_full_root_rmq"], expected_collect_ciro_full_root_rmq_sha256, "collect_ciro_full_root_rmq source sha256 mismatch"),
        "certified_implicit_root_oracle_sha256": (sources["certified_implicit_root_oracle"], expected_certified_implicit_root_oracle_sha256, "certified_implicit_root_oracle source sha256 mismatch"),
        "select_activation_quotient_code_transport_sha256": (
            sources["select_activation_quotient_code_transport"],
            expected_select_activation_quotient_code_transport_sha256,
            "select_activation_quotient_code_transport source sha256 mismatch",
        ),
        "certified_curvature_damped_root_oracle_sha256": (
            sources["certified_curvature_damped_root_oracle"],
            expected_certified_curvature_damped_root_oracle_sha256,
            "certified_curvature_damped_root_oracle source sha256 mismatch",
        ),
        "anchor_code_repair_sha256": (sources["anchor_code_repair"], expected_anchor_code_repair_sha256, "anchor_code_repair source sha256 mismatch"),
        "compose_gptq_blocks_sha256": (sources["compose_gptq_blocks"], expected_compose_gptq_blocks_sha256, "compose_gptq_blocks source sha256 mismatch"),
        "v5_negative_result_sha256": (sources["v5_negative_result"], expected_v5_negative_result_sha256, "V5 negative result sha256 mismatch"),
        "model_index_sha256": (index_path, expected_model_index_sha256, "model index sha256 mismatch"),
        "shard_sha256": (shard_path, expected_shard_sha256, "model shard sha256 mismatch"),
    }
    result: dict[str, Any] = {}
    for key, (path, expected, message) in checks.items():
        actual = helper.sha256_file(path)
        if actual != expected:
            raise ValueError(message)
        result[key] = actual
        result[key.removesuffix("_sha256") + "_path"] = str(path)
    return result


def write_failure(output: Path, *, phase: str, error: BaseException, context: Mapping[str, Any] | None = None) -> None:
    payload = {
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
        "materialized_pairs0": True,
        "materialized_models": 0,
        "not_quality_result": True,
        "context": dict(context or {}),
    }
    helper.write_json_no_overwrite(helper.failure_path(output), payload)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    phase = "preflight"
    try:
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        hashes = expected_hash_gate(
            model_dir=Path(args.model_dir),
            protocol_path=Path(args.protocol),
            expected_protocol_sha256=args.expected_protocol_sha256,
            expected_runner_sha256=args.expected_runner_sha256,
            expected_v7_core_sha256=args.expected_v7_core_sha256,
            expected_v4_core_sha256=args.expected_v4_core_sha256,
            expected_streaming_selector_sha256=args.expected_streaming_selector_sha256,
            expected_loader_sha256=args.expected_loader_sha256,
            expected_dependency_sha256=args.expected_dependency_sha256,
            expected_collect_ciro_curvature_rmq_sha256=args.expected_collect_ciro_curvature_rmq_sha256,
            expected_collect_ciro_full_root_streaming_sha256=args.expected_collect_ciro_full_root_streaming_sha256,
            expected_collect_ciro_full_root_rmq_sha256=args.expected_collect_ciro_full_root_rmq_sha256,
            expected_certified_implicit_root_oracle_sha256=args.expected_certified_implicit_root_oracle_sha256,
            expected_select_activation_quotient_code_transport_sha256=args.expected_select_activation_quotient_code_transport_sha256,
            expected_certified_curvature_damped_root_oracle_sha256=args.expected_certified_curvature_damped_root_oracle_sha256,
            expected_anchor_code_repair_sha256=args.expected_anchor_code_repair_sha256,
            expected_compose_gptq_blocks_sha256=args.expected_compose_gptq_blocks_sha256,
            expected_v5_negative_result_sha256=args.expected_v5_negative_result_sha256,
            expected_model_index_sha256=args.expected_model_index_sha256,
            expected_shard_sha256=args.expected_shard_sha256,
        )
        base = {
            "protocol": PROTOCOL,
            "created_at_utc": helper.utc_now(),
            "fixed_geometry": {
                "fixed_module": FIXED_MODULE,
                "row_start": FIXED_ROW_START,
                "row_chunk": FIXED_ROW_CHUNK,
                "sequential_chunk_rows": SEQUENTIAL_CHUNK_ROWS,
                "budget": BUDGET,
                "betas": list(BETAS),
                "warmup_sequence": list(WARMUP_SEQUENCE),
                "timed_sequence": list(TIMED_SEQUENCE),
                "positive_gate_min_pruning_ratio": MIN_PRUNING_RATIO,
                "positive_gate_max_endpoint_reductions": MAX_ENDPOINT_REDUCTIONS,
                "positive_gate_min_median_speedup": MIN_MEDIAN_SPEEDUP,
            },
            "hashes": hashes,
            "audit_not_accessed": True,
            "not_quality_result": True,
            "materialized_pairs0": True,
            "materialized_models": 0,
            "same_geometry_only_method_variable": True,
            "analytic_terms_not_real_calibration": True,
        }
        if args.preflight_only:
            result = {
                **base,
                "status": "preflight_passed",
                "cuda_accessed": False,
                "transformer_model_not_loaded": True,
                "quant_state_loaded": False,
                "benchmark_executed": False,
            }
            result["result_sha256"] = helper.json_sha256(result)
            helper.write_json_no_overwrite(output, result)
            return result

        phase = "cuda_gate"
        cuda_info = require_single_physical_gpu(args.physical_gpu)
        phase = "load_fixed_geometry"
        payload, loaded_paths = load_fixed_geometry(Path(args.model_dir))
        chunks_cpu = chunk_payload(payload)
        phase = "cuda_benchmark"
        device = torch.device("cuda:0")
        benchmark = run_timed_benchmark(chunks_cpu, device=device)
        gate = benchmark["gate"]
        result = {
            **base,
            "status": gate["status"],
            "failed_criteria": gate["failed_criteria"],
            "cuda_accessed": True,
            "transformer_model_not_loaded": True,
            "quant_state_loaded": True,
            "benchmark_executed": True,
            "cuda": cuda_info,
            "loaded_paths": loaded_paths,
            "geometry": geometry_summary(payload),
            "benchmark": benchmark,
        }
        result["result_sha256"] = helper.json_sha256(result)
        helper.write_json_no_overwrite(output, result)
        return result
    except BaseException as error:
        write_failure(output, phase=phase, error=error, context={"model_dir": str(args.model_dir)})
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run fixed CIRO-V7 exact-heap cascade CUDA microbenchmark")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--expected-protocol-sha256", required=True)
    parser.add_argument("--expected-runner-sha256", required=True)
    parser.add_argument("--expected-v7-core-sha256", required=True)
    parser.add_argument("--expected-v4-core-sha256", required=True)
    parser.add_argument("--expected-streaming-selector-sha256", required=True)
    parser.add_argument("--expected-loader-sha256", required=True)
    parser.add_argument("--expected-dependency-sha256", required=True)
    parser.add_argument("--expected-collect-ciro-curvature-rmq-sha256", required=True)
    parser.add_argument("--expected-collect-ciro-full-root-streaming-sha256", required=True)
    parser.add_argument("--expected-collect-ciro-full-root-rmq-sha256", required=True)
    parser.add_argument("--expected-certified-implicit-root-oracle-sha256", required=True)
    parser.add_argument("--expected-select-activation-quotient-code-transport-sha256", required=True)
    parser.add_argument("--expected-certified-curvature-damped-root-oracle-sha256", required=True)
    parser.add_argument("--expected-anchor-code-repair-sha256", required=True)
    parser.add_argument("--expected-compose-gptq-blocks-sha256", required=True)
    parser.add_argument("--expected-v5-negative-result-sha256", required=True)
    parser.add_argument("--expected-model-index-sha256", required=True)
    parser.add_argument("--expected-shard-sha256", required=True)
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
