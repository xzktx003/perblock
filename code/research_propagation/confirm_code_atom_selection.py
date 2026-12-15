"""Confirm frozen code-atom selections on held-out ARC options and Wiki guards.

No selection or checkpoint export is performed here.  The source manifest and
response artifacts are used only for provenance and for mapping frozen global
atom ids to sparse qweight coordinates; all reported confirmation metrics come
from finite qweight interventions on the evaluation manifest and Wiki guards.
"""
from __future__ import annotations

import argparse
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
    scores_tensor,
    split_phase_metrics,
    validate_layout,
    validate_sources,
    restore_selection_actions,
)
from research_propagation.probe_option_action_response import score_options_no_grad, sha256_file, validate_manifest
from research_propagation.select_counterfactual_blocks import load_checkpoint


def validate_confirmation_manifests(source: dict[str, Any], evaluation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    source_checked = validate_manifest(source)
    evaluation_checked = validate_manifest(evaluation)
    if source_checked["anchor"] != evaluation_checked["anchor"]:
        raise ValueError("source and evaluation manifests must use the same anchor")
    source_ids = {doc["id"] for doc in source_checked["documents"]}
    eval_ids = {doc["id"] for doc in evaluation_checked["documents"]}
    overlap = sorted(source_ids & eval_ids)
    if overlap:
        raise ValueError(f"evaluation documents overlap source documents: {overlap[:5]}")
    phases = {str(doc.get("phase", "")) for doc in evaluation_checked["documents"]}
    if phases != {"confirmation"}:
        raise ValueError("evaluation manifest documents must all have phase='confirmation'")
    return source_checked, evaluation_checked


def load_wiki_guard(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("wiki guard safetensors must contain input_ids or exactly one tensor")
    if ids.dtype != torch.long:
        ids = ids.long()
    if tuple(ids.shape) != (8, 2048):
        raise ValueError("wiki guard input ids must have shape [8, 2048]")
    return ids.cpu().contiguous()


def shifted_nll_from_logits(logits: torch.Tensor, input_ids: torch.Tensor) -> float:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits/input_ids shape mismatch")
    if input_ids.shape[1] != 2048:
        raise ValueError("Wiki guard sequences must have length 2048")
    if not torch.isfinite(logits).all():
        raise ValueError("finite logits required")
    loss = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
        reduction="mean",
    )
    return float(loss.detach().cpu())


def score_wiki_guard(model: torch.nn.Module, input_ids: torch.Tensor, device: torch.device) -> dict[str, Any]:
    per_segment = []
    with torch.no_grad():
        for row in input_ids:
            ids = row.unsqueeze(0).to(device)
            logits = model(input_ids=ids, use_cache=False).logits
            per_segment.append(shifted_nll_from_logits(logits, ids))
    average_nll = float(sum(per_segment) / len(per_segment))
    return {"per_segment_nll": per_segment, "average_nll": average_nll, "ppl": float(math.exp(average_nll))}


def full_option_scores(records: list[dict[str, Any]], documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": doc["id"],
            "phase": doc.get("phase", "unknown"),
            "gold_index": int(doc["gold_index"]),
            "scores": [float(value) for value in record["scores"]],
            "prediction": int(torch.tensor(record["scores"]).argmax()),
        }
        for doc, record in zip(documents, records)
    ]


def evaluate_model_state(
    model: torch.nn.Module,
    documents: list[dict[str, Any]],
    wiki_ids: torch.Tensor,
    device: torch.device,
    anchor_scores: torch.Tensor | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    arc_records = score_options_no_grad(model, documents, device)
    arc_scores = scores_tensor(arc_records)
    arc_seconds = time.perf_counter() - started
    wiki_started = time.perf_counter()
    wiki_result = score_wiki_guard(model, wiki_ids, device)
    return {
        "arc_metrics": split_phase_metrics(arc_scores, documents, anchor_scores),
        "arc_full_scores": full_option_scores(arc_records, documents),
        "wiki": wiki_result,
        "timing_seconds": {"arc": arc_seconds, "wiki": time.perf_counter() - wiki_started},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--wiki-guard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    source_manifest = json.loads(args.source_manifest.read_text())
    evaluation_manifest = json.loads(args.evaluation_manifest.read_text())
    source_checked, evaluation_checked = validate_confirmation_manifests(source_manifest, evaluation_manifest)
    metadata = json.loads((args.responses / "summary.json").read_text())
    frozen = json.loads((args.selection / "frozen_selection.json").read_text())
    validate_sources(args.responses, args.selection, args.source_manifest, metadata, frozen, expected_budget=256)
    response_tensors = load_file(str(args.responses / "responses.safetensors"), device="cpu")
    validate_layout(metadata.get("layout"), atom_count=int(response_tensors["responses"].shape[1]))
    dedup = deduplicate_selections(frozen["selections"], expected_budget=256)
    wiki_ids = load_wiki_guard(args.wiki_guard)

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    if args.max_cuda_memory_gib is not None:
        fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("invalid CUDA allocator memory cap")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(evaluation_checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    prep_seconds = time.perf_counter() - started

    anchor_started = time.perf_counter()
    anchor_result = evaluate_model_state(model, evaluation_checked["documents"], wiki_ids, device)
    anchor_scores = torch.tensor([row["scores"] for row in anchor_result["arc_full_scores"]], dtype=torch.float64)
    anchor_seconds = time.perf_counter() - anchor_started

    confirmation_results: dict[str, Any] = {}
    interventions = []
    intervention_forwards = 0
    intervention_started = time.perf_counter()
    for item in dedup["unique"]:
        unique_name = item["name"]
        bank = build_selected_bank(metadata["layout"], item["global_ids"])
        originals: dict[str, torch.Tensor] = {}
        apply_checks: list[dict[str, Any]] = []
        try:
            originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=128)
            result = evaluate_model_state(model, evaluation_checked["documents"], wiki_ids, device, anchor_scores)
            intervention_forwards += len(evaluation_checked["documents"]) * 4 + int(wiki_ids.shape[0])
        finally:
            restore_check = restore_selection_actions(modules, originals)
        confirmation_results[unique_name] = {
            "aliases": item["aliases"],
            "selected_global_ids": item["global_ids"],
            "selected_coordinate_count": len(item["global_ids"]),
            "apply_checks": apply_checks,
            "restore_check": restore_check,
            **result,
        }
        interventions.append({"unique": unique_name, "aliases": item["aliases"], "actual_eval_deduplicated": True})
    intervention_seconds = time.perf_counter() - intervention_started

    summary = {
        "protocol": {
            "responses": str(args.responses),
            "selection": str(args.selection),
            "source_manifest": str(args.source_manifest),
            "evaluation_manifest": str(args.evaluation_manifest),
            "wiki_guard": str(args.wiki_guard),
            "anchor": evaluation_checked["anchor"],
            "source_manifest_sha256": sha256_file(args.source_manifest),
            "evaluation_manifest_sha256": sha256_file(args.evaluation_manifest),
            "wiki_guard_sha256": sha256_file(args.wiki_guard),
            "frozen_selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
            "source_sha256": sha256_file(Path(__file__)),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "allocator_memory_cap_gib": args.max_cuda_memory_gib,
            "selection_inside_confirmation": False,
            "checkpoint_exports": 0,
            "source_documents": len(source_checked["documents"]),
            "evaluation_documents": len(evaluation_checked["documents"]),
            "wiki_guard_shape": list(wiki_ids.shape),
        },
        "anchor": anchor_result,
        "aliases": dedup["aliases"],
        "interventions": interventions,
        "confirmation_results": confirmation_results,
        "counts": {
            "selection_aliases": len(frozen["selections"]),
            "unique_interventions": len(dedup["unique"]),
            "anchor_forward_passes": len(evaluation_checked["documents"]) * 4 + int(wiki_ids.shape[0]),
            "intervention_forward_passes": intervention_forwards,
            "temporary_qweight_tensors_restored": sum(row["restore_check"]["qweight_tensors_restored"] for row in confirmation_results.values()),
            "checkpoint_exports": 0,
        },
        "timing_seconds": {
            "preparation": prep_seconds,
            "anchor": anchor_seconds,
            "interventions": intervention_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "held-out confirmation of frozen code-atom selections; no selection, response prediction, or checkpoint export",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "confirmation_results"}, indent=2))


if __name__ == "__main__":
    main()
