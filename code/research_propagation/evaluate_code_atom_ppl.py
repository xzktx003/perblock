"""Full-PPL finite audit for frozen code-atom selections.

This runner evaluates the original anchor and deduplicated frozen 256-code
patches on pre-tokenized Wiki/C4 input-id tensors.  It performs no selection,
exports no checkpoint, and restores qweights after each temporary intervention.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    deduplicate_selections,
    restore_selection_actions,
    validate_actual_code_counts,
    validate_layout,
    validate_sources,
)
from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.standalone_code_selection import load_standalone_selection


EXPECTED_INPUT_SHAPES = {"wiki": (146, 2048), "c4": (128, 2048)}


def load_ppl_inputs(path: Path) -> dict[str, torch.Tensor]:
    tensors = load_file(str(path), device="cpu")
    result: dict[str, torch.Tensor] = {}
    for name, shape in EXPECTED_INPUT_SHAPES.items():
        if name not in tensors:
            raise ValueError(f"inputs safetensors must contain {name}")
        ids = tensors[name]
        if ids.dtype not in (torch.int64, torch.long, torch.int32):
            raise ValueError(f"{name} input ids must be integer typed")
        ids = ids.long().cpu().contiguous()
        if tuple(ids.shape) != shape:
            raise ValueError(f"{name} input ids must have shape {list(shape)}")
        result[name] = ids
    return result


def shifted_nll_sum_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> tuple[float, int]:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits/input_ids shape mismatch")
    if input_ids.shape[1] != 2048:
        raise ValueError("PPL protocol requires sequence length 2048")
    if not torch.isfinite(logits).all():
        raise ValueError("finite logits required")
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    nll = F.cross_entropy(shift_logits.view(-1, shift_logits.shape[-1]), shift_labels.view(-1), reduction="sum")
    return float(nll.detach().cpu()), int(shift_labels.numel())


def evaluate_input_ids(model: torch.nn.Module, input_ids: torch.Tensor, device: torch.device, *, dataset: str) -> dict[str, Any]:
    started = time.perf_counter()
    total_nll = 0.0
    total_tokens = 0
    segment_results = []
    with torch.inference_mode():
        for index, row in enumerate(input_ids):
            ids = row.unsqueeze(0).to(device)
            logits = model(input_ids=ids, use_cache=False).logits
            nll_sum, tokens = shifted_nll_sum_from_logits(logits, ids)
            total_nll += nll_sum
            total_tokens += tokens
            segment_results.append({
                "segment": index,
                "tokens": tokens,
                "nll_sum": nll_sum,
                "mean_nll": nll_sum / tokens,
                "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
            })
    mean_nll = total_nll / total_tokens
    return {
        "dataset": dataset,
        "seqlen": 2048,
        "segments": int(input_ids.shape[0]),
        "tokens": total_tokens,
        "nll_sum": total_nll,
        "mean_nll": mean_nll,
        "perplexity": float(math.exp(mean_nll)),
        "elapsed_seconds": time.perf_counter() - started,
        "segment_results": segment_results,
    }


def evaluate_state(model: torch.nn.Module, inputs: dict[str, torch.Tensor], device: torch.device) -> dict[str, Any]:
    return {name: evaluate_input_ids(model, ids, device, dataset=name) for name, ids in inputs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, help="legacy response artifact; omit for a self-contained selection")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    parser.add_argument("--variable-budgets", action="store_true", help="require and replay per-rule actual_code_counts instead of fixed 256")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    source_manifest = json.loads(args.source_manifest.read_text())
    source_checked = validate_manifest(source_manifest)
    frozen = json.loads((args.selection / "frozen_selection.json").read_text())
    expected_budget = None if args.variable_budgets else 256
    if args.responses is None:
        frozen, standalone_checked, dedup = load_standalone_selection(
            args.selection,
            args.source_manifest,
            expected_budget=expected_budget,
            variable_budgets=args.variable_budgets,
        )
        if standalone_checked["anchor"] != source_checked["anchor"]:
            raise ValueError("standalone selection anchor mismatch")
        layout = frozen["layout"]
        response_hash = None
    else:
        metadata = json.loads((args.responses / "summary.json").read_text())
        validate_sources(
            args.responses,
            args.selection,
            args.source_manifest,
            metadata,
            frozen,
            expected_budget=expected_budget,
            variable_budgets=args.variable_budgets,
        )
        response_tensors = load_file(str(args.responses / "responses.safetensors"), device="cpu")
        validate_layout(metadata.get("layout"), atom_count=int(response_tensors["responses"].shape[1]))
        layout = metadata["layout"]
        response_hash = sha256_file(args.responses / "responses.safetensors")
        dedup = deduplicate_selections(frozen["selections"], expected_budget=expected_budget)
    actual_code_counts = validate_actual_code_counts(frozen) if args.variable_budgets else {
        name: len(selection["global_ids"]) for name, selection in frozen["selections"].items()
    }
    inputs = load_ppl_inputs(args.inputs)

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    if args.max_cuda_memory_gib is not None:
        fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("invalid CUDA allocator memory cap")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(source_checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    prep_seconds = time.perf_counter() - started

    anchor = evaluate_state(model, inputs, device)
    state_results: dict[str, Any] = {"anchor": {"aliases": ["anchor"], "ppl": anchor}}
    restoration_checks = []
    interventions = []
    intervention_started = time.perf_counter()
    for item in dedup["unique"]:
        unique_name = item["name"]
        bank = build_selected_bank(layout, item["global_ids"])
        originals: dict[str, torch.Tensor] = {}
        apply_checks: list[dict[str, Any]] = []
        try:
            originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=128)
            ppl = evaluate_state(model, inputs, device)
        finally:
            restore_check = restore_selection_actions(modules, originals)
        restoration_checks.append({"unique": unique_name, "aliases": item["aliases"], **restore_check})
        state_results[unique_name] = {
            "aliases": item["aliases"],
            "actual_code_counts": {alias: actual_code_counts[alias] for alias in item["aliases"]},
            "selected_global_ids": item["global_ids"],
            "selected_coordinate_count": len(item["global_ids"]),
            "apply_checks": apply_checks,
            "restore_check": restore_check,
            "ppl": ppl,
        }
        interventions.append({"unique": unique_name, "aliases": item["aliases"], "actual_eval_deduplicated": True})
    intervention_seconds = time.perf_counter() - intervention_started

    dataset_forwards = sum(ids.shape[0] for ids in inputs.values())
    summary = {
        "protocol": {
            "responses": None if args.responses is None else str(args.responses),
            "selection": str(args.selection),
            "source_manifest": str(args.source_manifest),
            "inputs": str(args.inputs),
            "anchor": source_checked["anchor"],
            "source_manifest_sha256": sha256_file(args.source_manifest),
            "inputs_sha256": sha256_file(args.inputs),
            "responses_safetensors_sha256": response_hash,
            "self_contained_selection": args.responses is None,
            "frozen_selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
            "source_sha256": sha256_file(Path(__file__)),
            "input_shapes": {name: list(ids.shape) for name, ids in inputs.items()},
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "allocator_memory_cap_gib": args.max_cuda_memory_gib,
            "variable_budgets": args.variable_budgets,
            "actual_code_counts": actual_code_counts,
            "selection_inside_ppl_audit": False,
            "checkpoint_exports": 0,
            "ppl_protocol": "evaluate_ppl.py-compatible shifted logits.float cross_entropy reduction=sum, tokens=segments*2047",
        },
        "aliases": dedup["aliases"],
        "interventions": interventions,
        "state_results": state_results,
        "restoration_checks": restoration_checks,
        "counts": {
            "selection_aliases": len(frozen["selections"]),
            "unique_interventions": len(dedup["unique"]),
            "states_evaluated": 1 + len(dedup["unique"]),
            "forward_passes": dataset_forwards * (1 + len(dedup["unique"])),
            "temporary_qweight_tensors_restored": sum(row["qweight_tensors_restored"] for row in restoration_checks),
            "checkpoint_exports": 0,
        },
        "timing_seconds": {
            "preparation": prep_seconds,
            "interventions": intervention_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "full PPL finite audit of frozen code-atom selections; no selection or checkpoint export",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "state_results"}, indent=2))


if __name__ == "__main__":
    main()
