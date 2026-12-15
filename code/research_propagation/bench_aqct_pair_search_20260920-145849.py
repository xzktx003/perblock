"""Counterbalanced whole-model benchmark for exact AQCT pair enumeration."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

import torch

from research_propagation.probe_option_action_response import sha256_file
from research_propagation.select_activation_quotient_code_transport import (
    DEFAULT_ENDPOINTS_PER_SIGN,
    DEFAULT_MAX_MODULE_CANDIDATES,
    PAIR_JOIN_ROW_GROUP_CHUNK_SIZE,
    build_proposal_candidates_for_module,
    construction_batch,
    json_sha256,
    load_checkpoint,
    load_construction_inputs,
    module_response_terms_from_tensors,
    validate_aqct_input_manifest,
)
from research_propagation.select_nll_code_atoms import causal_shift_mean_nll


MEASURED_REPETITIONS = 3


def _read_canonical_candidates(proposals) -> list[dict]:
    return [candidate.to_dict() for candidate in sorted(proposals, key=lambda candidate: candidate.id)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--construction-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("benchmark requires exactly one visible GPU via CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.output.exists():
        raise FileExistsError(args.output)

    input_manifest = validate_aqct_input_manifest(
        args.input_manifest,
        anchor=str(args.anchor),
        construction_inputs=args.construction_inputs,
    )
    input_ids = load_construction_inputs(args.construction_inputs)
    proposal_batch = construction_batch(input_ids, logical_segment=4)
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_properties(device)
    model, _ = load_checkpoint(
        str(args.anchor),
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "qweight")
        and hasattr(module, "qzeros")
        and getattr(module, "bits", None) == 3
    }
    if not modules:
        raise RuntimeError("no W3 quantized modules found")

    runs: list[dict] = []
    started = time.perf_counter()

    def run_paired_once(phase: str, index: int) -> dict:
        proposals = {mode: [] for mode in ("dense", "bucketed")}
        reject_counts = {mode: defaultdict(int) for mode in ("dense", "bucketed")}
        builder_seconds = {mode: 0.0 for mode in ("dense", "bucketed")}
        builder_peak_bytes = {mode: 0 for mode in ("dense", "bucketed")}
        module_visit_count = 0
        full_peak_bytes = int(torch.cuda.memory_allocated(device))
        handles = []

        def hook_for(name: str, module: torch.nn.Module):
            def forward_hook(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
                activation_holder = [inputs[0].detach()]
                if not output.requires_grad:
                    output.requires_grad_(True)

                def backward(gradient: torch.Tensor):
                    nonlocal module_visit_count, full_peak_bytes
                    activations = activation_holder.pop()
                    terms = module_response_terms_from_tensors(activations, gradient.detach())
                    torch.cuda.synchronize(device)
                    first = ("dense", "bucketed") if module_visit_count % 2 == 0 else ("bucketed", "dense")
                    module_visit_count += 1
                    full_peak_bytes = max(full_peak_bytes, int(torch.cuda.max_memory_allocated(device)))
                    for pair_search in first:
                        baseline_allocated = int(torch.cuda.memory_allocated(device))
                        torch.cuda.reset_peak_memory_stats(device)
                        run_started = time.perf_counter()
                        module_proposals, rejects = build_proposal_candidates_for_module(
                            module_name=name,
                            module=module,
                            terms=terms,
                            activations=activations,
                            endpoints_per_sign=DEFAULT_ENDPOINTS_PER_SIGN,
                            max_module_candidates=DEFAULT_MAX_MODULE_CANDIDATES,
                            pair_search=pair_search,
                        )
                        torch.cuda.synchronize(device)
                        builder_seconds[pair_search] += time.perf_counter() - run_started
                        peak_allocated = int(torch.cuda.max_memory_allocated(device))
                        full_peak_bytes = max(full_peak_bytes, peak_allocated)
                        builder_peak_bytes[pair_search] = max(
                            builder_peak_bytes[pair_search],
                            max(peak_allocated - baseline_allocated, 0),
                        )
                        proposals[pair_search].extend(module_proposals)
                        for key, value in rejects.items():
                            reject_counts[pair_search][key] += value
                    return gradient

                output.register_hook(backward)

            return forward_hook

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        run_started = time.perf_counter()
        try:
            for name, module in modules.items():
                handles.append(module.register_forward_hook(hook_for(name, module)))
            ids = proposal_batch.to(device)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits
            loss = causal_shift_mean_nll(logits, ids)
            loss.backward()
            torch.cuda.synchronize(device)
        finally:
            for handle in handles:
                handle.remove()

        elapsed_seconds = time.perf_counter() - run_started
        full_peak_bytes = max(full_peak_bytes, int(torch.cuda.max_memory_allocated(device)))
        canonical = {mode: _read_canonical_candidates(proposals[mode]) for mode in proposals}
        rejects = {mode: dict(sorted(reject_counts[mode].items())) for mode in reject_counts}
        candidates_equal = canonical["dense"] == canonical["bucketed"]
        rejects_equal = rejects["dense"] == rejects["bucketed"]
        common_seconds = elapsed_seconds - sum(builder_seconds.values())
        if module_visit_count != len(modules):
            raise RuntimeError(f"expected {len(modules)} W3 module hooks, observed {module_visit_count}")
        return {
            "phase": phase,
            "index": index,
            "elapsed_seconds_with_both_generators": elapsed_seconds,
            "estimated_common_forward_backward_and_hook_seconds": common_seconds,
            "builder_seconds": builder_seconds,
            "estimated_single_mode_total_seconds": {
                mode: common_seconds + builder_seconds[mode] for mode in builder_seconds
            },
            "builder_incremental_peak_cuda_allocated_bytes": builder_peak_bytes,
            "whole_pass_peak_cuda_allocated_bytes": full_peak_bytes,
            "proposal_nll": float(loss.detach().cpu()),
            "candidate_count": {mode: len(canonical[mode]) for mode in canonical},
            "candidate_sha256": {mode: json_sha256(canonical[mode]) for mode in canonical},
            "candidates_equal_on_same_gradients": candidates_equal,
            "reject_counts_equal_on_same_gradients": rejects_equal,
            "reject_counts": rejects,
            "forward_passes": 1,
            "backward_passes": 1,
        }

    def write_result(result: dict) -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(result, indent=2, sort_keys=True))

    try:
        runs.append(run_paired_once("warmup", 1))
        for index in range(1, MEASURED_REPETITIONS + 1):
            runs.append(run_paired_once("measured", index))
    except Exception as error:
        failure = {
            "protocol": "aqct_exact_bf16_pair_join_gate_a",
            "status": "execution_error",
            "gate_passed": False,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "completed_runs": runs,
            "model": {"anchor": str(args.anchor), "w3_module_count": len(modules)},
            "compute": {
                "visible_device": 0,
                "gpu_name": gpu.name,
                "visible_gpu_count": torch.cuda.device_count(),
                "pair_join_row_group_chunk_size": PAIR_JOIN_ROW_GROUP_CHUNK_SIZE,
                "endpoints_per_sign": DEFAULT_ENDPOINTS_PER_SIGN,
                "max_module_candidates": DEFAULT_MAX_MODULE_CANDIDATES,
            },
            "data": {
                "dataset": input_manifest["dataset"],
                "logical_segment": 4,
                "construction_inputs_sha256": sha256_file(args.construction_inputs),
            },
            "source_sha256": sha256_file(
                Path(__file__).resolve().parent / "select_activation_quotient_code_transport.py"
            ),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "elapsed_total_seconds": time.perf_counter() - started,
        }
        write_result(failure)
        return 2

    measured = [run for run in runs if run["phase"] == "measured"]
    times = {
        mode: [run["estimated_single_mode_total_seconds"][mode] for run in measured]
        for mode in ("dense", "bucketed")
    }
    builder_times = {
        mode: [run["builder_seconds"][mode] for run in measured]
        for mode in ("dense", "bucketed")
    }
    peaks = {
        mode: [run["builder_incremental_peak_cuda_allocated_bytes"][mode] for run in measured]
        for mode in ("dense", "bucketed")
    }
    medians = {pair_search: statistics.median(values) for pair_search, values in times.items()}
    median_builder_times = {
        pair_search: statistics.median(values) for pair_search, values in builder_times.items()
    }
    speedup = medians["dense"] / medians["bucketed"]
    median_peak = {pair_search: statistics.median(values) for pair_search, values in peaks.items()}
    exact_equivalence = all(
        run["candidates_equal_on_same_gradients"] and run["reject_counts_equal_on_same_gradients"] for run in runs
    )
    memory_ok = median_peak["bucketed"] <= median_peak["dense"] * 1.05
    speed_gate = speedup >= 1.05
    gate_passed = exact_equivalence and memory_ok and speed_gate
    result = {
        "protocol": "aqct_exact_bf16_pair_join_gate_a",
        "status": "pass" if gate_passed else "negative_gate",
        "gate_passed": gate_passed,
        "exact_equivalence": exact_equivalence,
        "speed_gate_passed": speed_gate,
        "memory_gate_passed": memory_ok,
        "measured_speedup_dense_over_bucketed": speedup,
        "median_elapsed_seconds": medians,
        "median_builder_seconds": median_builder_times,
        "median_incremental_peak_cuda_allocated_bytes": median_peak,
        "candidate_count": runs[0]["candidate_count"],
        "candidate_sha256": runs[0]["candidate_sha256"],
        "candidate_hash_stable_across_model_passes": {
            mode: len({run["candidate_sha256"][mode] for run in runs}) == 1
            for mode in ("dense", "bucketed")
        },
        "data": {
            "dataset": input_manifest["dataset"],
            "logical_segment": 4,
            "seqlen": 2048,
            "construction_inputs": str(args.construction_inputs),
            "construction_inputs_sha256": sha256_file(args.construction_inputs),
            "input_manifest": str(args.input_manifest),
            "input_manifest_sha256": sha256_file(args.input_manifest),
        },
        "model": {
            "anchor": str(args.anchor),
            "loader": "transformers",
            "gptq_backend": "torch",
            "dtype": "bfloat16",
            "w3_module_count": len(modules),
        },
        "compute": {
            "visible_device": 0,
            "gpu_name": gpu.name,
            "gpu_total_memory_bytes": int(gpu.total_memory),
            "visible_gpu_count": torch.cuda.device_count(),
            "endpoints_per_sign": DEFAULT_ENDPOINTS_PER_SIGN,
            "max_module_candidates": DEFAULT_MAX_MODULE_CANDIDATES,
            "pair_join_row_group_chunk_size": PAIR_JOIN_ROW_GROUP_CHUNK_SIZE,
            "warmup_passes": 1,
            "measured_passes": MEASURED_REPETITIONS,
            "within_module_order": "alternates dense-first and bucketed-first by backward module index",
        },
        "source_sha256": sha256_file(Path(__file__).resolve().parent / "select_activation_quotient_code_transport.py"),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_total_seconds": time.perf_counter() - started,
        "runs": runs,
    }
    write_result(result)
    return 0 if exact_equivalence else 2


if __name__ == "__main__":
    raise SystemExit(main())
