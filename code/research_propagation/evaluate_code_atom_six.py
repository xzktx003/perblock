"""Run six-task lm_eval with an in-memory frozen code-atom patch.

The wrapper loads the original anchor once, optionally applies one frozen
selection in memory, calls ``evaluate_six_tasks.main`` with the injected model,
and restores qweights in ``finally``.  It never exports a patched checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch
from safetensors.torch import load_file

from research_propagation import evaluate_six_tasks
from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    restore_selection_actions,
    validate_actual_code_counts,
    validate_layout,
    validate_sources,
)
from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.standalone_code_selection import load_standalone_selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, help="legacy response artifact; omit for a self-contained selection")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--rule", required=True, help="anchor or a key in frozen_selection.json selections")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    parser.add_argument("--variable-budgets", action="store_true", help="require and replay per-rule actual_code_counts instead of fixed 256")
    return parser.parse_args()


def validate_rule(frozen: dict[str, Any], rule: str, *, variable_budgets: bool = False) -> list[int] | None:
    if rule == "anchor":
        return None
    selections = frozen.get("selections")
    if not isinstance(selections, dict) or rule not in selections:
        raise ValueError(f"unknown rule {rule!r}; expected 'anchor' or one of {sorted(selections or {})}")
    ids = [int(value) for value in selections[rule].get("global_ids", [])]
    if len(set(ids)) != len(ids) or any(value < 0 for value in ids):
        raise ValueError("selected rule global ids must be unique nonnegative values")
    if variable_budgets:
        counts = validate_actual_code_counts(frozen)
        if len(ids) != counts[rule]:
            raise ValueError("selected rule actual_code_counts mismatch")
    elif len(ids) != 256:
        raise ValueError("selected rule must contain exactly 256 unique nonnegative global ids")
    return ids


def maybe_set_cuda_memory_cap(max_cuda_memory_gib: float | None, device: torch.device) -> dict[str, Any]:
    if max_cuda_memory_gib is None:
        return {"requested_gib": None, "applied": False}
    if max_cuda_memory_gib <= 0:
        raise ValueError("--max-cuda-memory-gib must be positive")
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"requested_gib": max_cuda_memory_gib, "applied": False}
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    fraction = min(max_cuda_memory_gib / total_gib, 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    return {"requested_gib": max_cuda_memory_gib, "device_total_gib": total_gib, "fraction": fraction, "applied": True}


def make_six_args(anchor: str, rule: str, frozen_hash: str, output: Path) -> argparse.Namespace:
    return argparse.Namespace(
        model=anchor,
        model_key=f"code_atom_{rule}_{frozen_hash[:12]}",
        output=str(output / "six_tasks_full.json"),
        device="cuda:0",
        dtype="bfloat16",
        batch_size=8,
        loader="transformers",
        gptq_backend="torch",
        trust_remote_code=False,
        samples_dir=output / "samples",
    )


def run_evaluation(
    args: argparse.Namespace,
    *,
    load_model_fn: Callable[[argparse.Namespace], tuple[Any, torch.nn.Module, Any]] = evaluate_six_tasks._load_model,
    six_main_fn: Callable[..., None] = evaluate_six_tasks.main,
) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    source_manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(source_manifest)
    frozen = json.loads((args.selection / "frozen_selection.json").read_text())
    responses = getattr(args, "responses", None)
    variable_budgets = bool(getattr(args, "variable_budgets", False))
    expected_budget = None if variable_budgets else 256
    if responses is None:
        frozen, standalone_checked, _dedup = load_standalone_selection(
            args.selection,
            args.source_manifest,
            expected_budget=expected_budget,
            variable_budgets=variable_budgets,
        )
        if standalone_checked["anchor"] != checked["anchor"]:
            raise ValueError("standalone selection anchor mismatch")
        layout = frozen["layout"]
        response_hash = None
    else:
        metadata = json.loads((responses / "summary.json").read_text())
        validate_sources(
            responses,
            args.selection,
            args.source_manifest,
            metadata,
            frozen,
            expected_budget=expected_budget,
            variable_budgets=variable_budgets,
        )
        response_tensors = load_file(str(responses / "responses.safetensors"), device="cpu")
        validate_layout(metadata.get("layout"), atom_count=int(response_tensors["responses"].shape[1]))
        layout = metadata["layout"]
        response_hash = sha256_file(responses / "responses.safetensors")
    actual_code_counts = validate_actual_code_counts(frozen) if variable_budgets else {
        name: len(selection["global_ids"]) for name, selection in frozen["selections"].items()
    }
    selected_ids = validate_rule(frozen, args.rule, variable_budgets=variable_budgets)
    frozen_hash = sha256_file(args.selection / "frozen_selection.json")
    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    memory_cap = maybe_set_cuda_memory_cap(getattr(args, "max_cuda_memory_gib", None), device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    six_args = make_six_args(checked["anchor"], args.rule, frozen_hash, args.output)
    protocol = {
        "started_at_unix": time.time(),
        "pid": os.getpid(),
        "responses": None if responses is None else str(responses),
        "selection": str(args.selection),
        "source_manifest": str(args.source_manifest),
        "anchor": checked["anchor"],
        "rule": args.rule,
        "source_manifest_sha256": sha256_file(args.source_manifest),
        "responses_safetensors_sha256": response_hash,
        "self_contained_selection": responses is None,
        "frozen_selection_sha256": frozen_hash,
        "source_sha256": sha256_file(Path(__file__)),
        "evaluate_six_tasks_sha256": sha256_file(Path(evaluate_six_tasks.__file__)),
        "loader": "transformers",
        "dtype": "bfloat16",
        "batch_size": 8,
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_memory_cap": memory_cap,
        "variable_budgets": variable_budgets,
        "actual_code_counts": actual_code_counts,
        "selected_actual_code_count": None if selected_ids is None else len(selected_ids),
        "tasks": list(evaluate_six_tasks.TASKS),
        "metrics_selection": evaluate_six_tasks.PRIMARY_METRICS,
        "selection_inside_evaluation": False,
        "checkpoint_exports": 0,
        "model_key": six_args.model_key,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    tokenizer, model, wrapper = load_model_fn(six_args)
    if hasattr(model, "eval"):
        model.eval()
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    originals: dict[str, torch.Tensor] = {}
    apply_checks: list[dict[str, Any]] = []
    restored: dict[str, Any] | None = None
    try:
        if selected_ids is not None:
            bank = build_selected_bank(layout, selected_ids)
            originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=128)
        six_main_fn(six_args, model_bundle=(tokenizer, model, wrapper))
    finally:
        restored = restore_selection_actions(modules, originals)
        (args.output / "restoration.json").write_text(json.dumps({
            "rule": args.rule, "restore_check": restored,
            "recorded_at_unix": time.time(),
            "scope": "restoration only; does not assert evaluation completion",
        }, indent=2), encoding="utf-8")
    result = {
        "protocol": protocol,
        "rule": args.rule,
        "apply_checks": apply_checks,
        "restore_check": restored,
        "timing_seconds": {"total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
        "core_output": str(Path(six_args.output)),
        "samples_dir": str(six_args.samples_dir),
        "scope": "in-memory six-task evaluation of frozen code-atom rule; no checkpoint export",
    }
    (args.output / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    args = parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    result = run_evaluation(args)
    print(json.dumps({key: value for key, value in result.items() if key != "protocol"}, indent=2))


if __name__ == "__main__":
    main()
