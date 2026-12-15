"""Freeze code atoms from construction task-CE gradients only.

The response artifact is used only for its coordinate layout and response-file
hash compatibility.  This selector does not load the response matrix and does
not use audit/test labels.  It performs two passes over construction documents:
first no-grad option scoring to form CE coefficients, then unweighted score
backward passes whose contractions accumulate one CE-gradient vector.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from research_propagation.option_action_response import continuation_score
from research_propagation.probe_option_action_response import build_layer_displacements, load_checkpoint, sha256_file, validate_manifest
from research_propagation.select_nll_code_atoms import rank_lowest_mean_scores, verify_layout_matches_bank_displacements
from research_propagation.sparse_option_atoms import sparse_atom_responses


def construction_documents(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    checked = validate_manifest(manifest)
    docs = [doc for doc in checked["documents"] if doc.get("phase") == "construction"]
    if len(docs) != 16:
        raise ValueError("task-CE selector requires exactly 16 construction documents")
    if any(len(doc.get("encoded_options", [])) != 4 for doc in docs):
        raise ValueError("task-CE selector requires four options per construction document")
    if len({doc["id"] for doc in docs}) != len(docs):
        raise ValueError("construction document ids must be unique")
    return docs


def task_ce_coefficients(scores: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    scores = torch.as_tensor(scores, dtype=torch.float64)
    gold = torch.as_tensor(gold, dtype=torch.long)
    if scores.ndim != 2 or scores.shape[1] != 4:
        raise ValueError("scores must have shape [documents, 4]")
    if gold.ndim != 1 or gold.numel() != scores.shape[0]:
        raise ValueError("gold labels must have shape [documents]")
    if not torch.isfinite(scores).all() or not ((gold >= 0) & (gold < 4)).all():
        raise ValueError("finite scores and gold labels in [0, 3] required")
    coeff = scores.softmax(dim=1)
    coeff[torch.arange(scores.shape[0]), gold] -= 1.0
    return coeff / scores.shape[0]


def maybe_set_cuda_memory_cap(max_cuda_memory_gib: float | None, device: torch.device) -> dict[str, Any]:
    if max_cuda_memory_gib is None:
        return {"requested_gib": None, "applied": False}
    if max_cuda_memory_gib <= 0:
        raise ValueError("--max-cuda-memory-gib must be positive")
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    fraction = min(max_cuda_memory_gib / total_gib, 1.0)
    torch.cuda.set_per_process_memory_fraction(fraction, device=device)
    return {"requested_gib": max_cuda_memory_gib, "device_total_gib": total_gib, "fraction": fraction, "applied": True}


def accumulate_streamed_chain_rule(target: torch.Tensor, start: int, stop: int, values: torch.Tensor, coefficient: float) -> None:
    """Accumulate one option's atom responses with matrix-compatible rounding.

    Existing response collection stores each per-option contraction as float32.
    For a streamed selector to match that arithmetic, the contraction is first
    rounded to float32, then promoted to float64 and multiplied by the detached
    task-CE coefficient.  The model backward itself remains an unweighted score
    backward; only the already-detached sparse contraction is scaled.
    """

    if stop - start != values.numel():
        raise ValueError("target slice length and atom response length differ")
    target[start:stop] += values.detach().cpu().float().double() * float(coefficient)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    start_unix = time.time()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
    docs = construction_documents(manifest)
    if not manifest.get("protocol", {}).get("construction_labels_allowed"):
        raise ValueError("construction labels must be explicitly allowed")
    metadata = json.loads((args.responses / "summary.json").read_text())
    if metadata.get("protocol", {}).get("manifest_sha256") != sha256_file(args.source_manifest):
        raise ValueError("response metadata manifest hash mismatch")
    if metadata.get("protocol", {}).get("anchor") != checked["anchor"]:
        raise ValueError("response metadata anchor does not match source manifest")
    response_path = args.responses / "responses.safetensors"
    if not response_path.is_file():
        raise FileNotFoundError(response_path)
    bank_path = args.probe / "sparse_action_coordinates.safetensors"
    if not bank_path.is_file():
        raise FileNotFoundError(bank_path)
    bank_summary_path = args.probe / "summary.json"
    if bank_summary_path.is_file():
        bank_summary = json.loads(bank_summary_path.read_text())
        if bank_summary.get("protocol", {}).get("anchor") != checked["anchor"]:
            raise ValueError("probe bank anchor does not match source manifest")

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    memory_cap = maybe_set_cuda_memory_cap(args.max_cuda_memory_gib, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    bank = load_file(str(bank_path), device="cpu")
    displacements = build_layer_displacements(modules, bank, checked["diagnostic_layers"], device=device)
    atom_count = verify_layout_matches_bank_displacements(metadata["layout"], displacements, bank)
    layout_by_module = {str(entry["module"]): entry for entry in metadata["layout"]}
    preparation_seconds = time.perf_counter() - started

    scoring_started = time.perf_counter()
    option_scores = []
    with torch.no_grad():
        for doc in docs:
            doc_scores = []
            for option in doc["encoded_options"]:
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                score = continuation_score(logits, ids, int(option["context_tokens"]), choice_characters=int(option["choice_characters"]))
                doc_scores.append(float(score.detach().cpu()))
            option_scores.append(doc_scores)
    score_seconds = time.perf_counter() - scoring_started
    score_tensor = torch.tensor(option_scores, dtype=torch.float64)
    gold = torch.tensor([int(doc["gold_index"]) for doc in docs], dtype=torch.long)
    coefficients = task_ce_coefficients(score_tensor, gold)

    current = {"scores": None, "coefficient": 0.0}
    handles = []

    def hook_for(module_name: str):
        entry = layout_by_module[module_name]

        def forward_hook(_module, inputs, output):
            if current["scores"] is None:
                return
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient):
                _, values = sparse_atom_responses(inputs[0], gradient, displacements[module_name])
                accumulate_streamed_chain_rule(current["scores"], int(entry["start"]), int(entry["stop"]), values, current["coefficient"])
                return gradient

            output.register_hook(backward)

        return forward_hook

    backward_started = time.perf_counter()
    atom_scores = torch.zeros(atom_count, dtype=torch.float64)
    backward_passes = 0
    try:
        for module_name in layout_by_module:
            handles.append(modules[module_name].register_forward_hook(hook_for(module_name)))
        for doc_index, doc in enumerate(docs):
            for option_index, option in enumerate(doc["encoded_options"]):
                current["coefficient"] = float(coefficients[doc_index, option_index])
                current["scores"] = atom_scores
                ids = torch.tensor(option["input_ids"], dtype=torch.long, device=device)
                model.zero_grad(set_to_none=True)
                logits = model(input_ids=ids.unsqueeze(0), use_cache=False).logits[0]
                score = continuation_score(logits, ids, int(option["context_tokens"]), choice_characters=int(option["choice_characters"]))
                score.backward()
                backward_passes += 1
                current["scores"] = None
                current["coefficient"] = 0.0
                del logits, score
    finally:
        current["scores"] = None
        for handle in handles:
            handle.remove()
    backward_seconds = time.perf_counter() - backward_started
    global_ids = rank_lowest_mean_scores(atom_scores.reshape(1, -1), 256)

    save_file({"atom_task_ce_scores": atom_scores}, str(args.output / "atom_task_ce_scores.safetensors"))
    frozen = {
        "manifest_sha256": sha256_file(args.source_manifest),
        "response_sha256": sha256_file(response_path),
        "source_sha256": sha256_file(Path(__file__)),
        "coordinate_provenance_only": True,
        "probe_bank_sha256": sha256_file(bank_path),
        "budget": 256,
        "construction_ids": [doc["id"] for doc in docs],
        "selections": {"task_ce_gradient": {"global_ids": global_ids, "rule": "construction task CE gradient, lowest first"}},
        "selection_total_seconds": time.perf_counter() - started,
    }
    (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    receipt = {
        "scope": "receipt; no evaluation performed",
        "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
        "atom_task_ce_scores_sha256": sha256_file(args.output / "atom_task_ce_scores.safetensors"),
    }
    (args.output / "audit.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary = {
        "protocol": {
            "responses": str(args.responses),
            "source_manifest": str(args.source_manifest),
            "probe": str(args.probe),
            "anchor": checked["anchor"],
            "manifest_sha256": sha256_file(args.source_manifest),
            "response_sha256": sha256_file(response_path),
            "probe_bank_sha256": sha256_file(bank_path),
            "source_sha256": sha256_file(Path(__file__)),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "pid": os.getpid(),
            "start_unix": start_unix,
            "cuda_memory_cap": memory_cap,
            "construction_documents": 16,
            "labels_used": "construction only",
            "audit_or_test_labels_used": False,
            "response_values_used_for_ranking": False,
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
        },
        "atom_count": atom_count,
        "budget": 256,
        "selected_global_ids": global_ids,
        "initial_task_ce": float(torch.nn.functional.cross_entropy(score_tensor, gold, reduction="mean")),
        "counts": {"no_grad_option_forwards": 64, "weighted_option_forwards": 64, "backward_passes": backward_passes, "candidate_materializations": 0, "checkpoint_exports": 0},
        "timing_seconds": {"preparation": preparation_seconds, "no_grad_scoring": score_seconds, "weighted_backwards": backward_seconds, "total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cost_note": "construction task-CE selector uses 64 no-grad option forwards plus 64 unweighted option backward passes for 16 four-choice documents; hooks multiply detached float32-rounded atom contractions by CE coefficients, matching matrix-style chain-rule arithmetic without storing per-option atom columns, but it is not fewer backward passes than construction-only matrix collection",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "selected_global_ids"}, indent=2))


if __name__ == "__main__":
    main()
