"""Finite construction-set confirmation for a self-contained code selection.

This script performs no selection and exports no checkpoint.  It evaluates the
already frozen rule only on its construction documents, then restores qweights.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    restore_selection_actions,
    scores_tensor,
    split_phase_metrics,
)
from research_propagation.probe_option_action_response import score_options_no_grad, sha256_file
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.select_sink_channel_code_atoms import maybe_set_cuda_memory_cap
from research_propagation.select_task_ce_code_atoms import construction_documents
from research_propagation.standalone_code_selection import load_standalone_selection


def evaluate_documents(model: torch.nn.Module, documents: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
    records = score_options_no_grad(model, documents, device)
    scores = scores_tensor(records)
    return scores, {
        "metrics": split_phase_metrics(scores, documents),
        "scores": [
            {"id": doc["id"], "gold_index": int(doc["gold_index"]), "scores": [float(x) for x in record["scores"]],
             "prediction": int(torch.tensor(record["scores"]).argmax())}
            for doc, record in zip(documents, records)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--rule", default="sink_channel_task_ce")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    frozen, checked, _dedup = load_standalone_selection(
        args.selection,
        args.source_manifest,
        expected_source_path=Path(__file__).with_name("select_sink_channel_code_atoms.py"),
    )
    if args.rule not in frozen["selections"]:
        raise ValueError(f"unknown frozen rule: {args.rule}")
    manifest = json.loads(args.source_manifest.read_text())
    documents = construction_documents(manifest)
    frozen_ids = [str(value) for value in frozen.get("construction_ids", [])]
    if frozen_ids != [str(doc["id"]) for doc in documents]:
        raise ValueError("frozen construction ids differ from source manifest")
    selected_ids = [int(value) for value in frozen["selections"][args.rule]["global_ids"]]
    bank = build_selected_bank(frozen["layout"], selected_ids)

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    memory_cap = maybe_set_cuda_memory_cap(args.max_cuda_memory_gib, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    anchor_scores, anchor = evaluate_documents(model, documents, device)
    originals: dict[str, torch.Tensor] = {}
    try:
        originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=128)
        patch_scores, patch = evaluate_documents(model, documents, device)
        patch["metrics"] = split_phase_metrics(patch_scores, documents, anchor_scores)
    finally:
        restore_check = restore_selection_actions(modules, originals)

    result = {
        "protocol": {
            "selection": str(args.selection), "source_manifest": str(args.source_manifest), "anchor": checked["anchor"],
            "rule": args.rule, "frozen_selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
            "source_manifest_sha256": sha256_file(args.source_manifest), "source_sha256": sha256_file(Path(__file__)),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"], "cuda_memory_cap": memory_cap,
            "selection_inside_confirmation": False, "heldout_documents_used": 0, "checkpoint_exports": 0,
        },
        "anchor": anchor,
        "patch": patch,
        "apply_checks": apply_checks,
        "restore_check": restore_check,
        "counts": {"anchor_forwards": len(documents) * 4, "patch_forwards": len(documents) * 4, "selected_codes": len(selected_ids)},
        "timing_seconds": {"total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "finite construction-only confirmation of a pre-frozen self-contained code selection",
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("anchor", "patch")}, indent=2))


if __name__ == "__main__":
    main()
