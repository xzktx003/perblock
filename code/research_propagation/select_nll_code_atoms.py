"""Freeze code-atom selections from calibration NLL gradients only.

The response directory is used only for coordinate provenance (summary layout
and response-file hash compatibility).  ARC labels, ARC scores, and response
matrix values are not read for ranking.  No qweights are edited and no candidate
checkpoint is materialized.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from research_propagation.audit_code_atom_selection import validate_layout
from research_propagation.probe_option_action_response import (
    build_layer_displacements,
    load_checkpoint,
    module_layer,
    sha256_file,
    validate_manifest,
)
from research_propagation.sparse_option_atoms import sparse_atom_responses


def load_calibration_inputs(path: Path) -> torch.Tensor:
    tensors = load_file(str(path), device="cpu")
    if "input_ids" in tensors:
        ids = tensors["input_ids"]
    elif len(tensors) == 1:
        ids = next(iter(tensors.values()))
    else:
        raise ValueError("calibration safetensors must contain input_ids or exactly one tensor")
    if ids.dtype not in (torch.int64, torch.long, torch.int32):
        raise ValueError("calibration input_ids must be integer typed")
    ids = ids.long().cpu().contiguous()
    if tuple(ids.shape) != (3, 2048):
        raise ValueError("calibration input_ids must have shape [3, 2048]")
    return ids


def causal_shift_mean_nll(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2 or logits.shape[:2] != input_ids.shape:
        raise ValueError("logits/input_ids shape mismatch")
    if input_ids.shape[1] != 2048:
        raise ValueError("NLL selector requires sequence length 2048")
    if not torch.isfinite(logits).all():
        raise ValueError("finite logits required")
    return F.cross_entropy(
        logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
        input_ids[:, 1:].reshape(-1),
        reduction="mean",
    )


def rank_lowest_mean_scores(scores: torch.Tensor, budget: int) -> list[int]:
    if scores.ndim != 2:
        raise ValueError("atom score tensor must have shape [segments, atoms]")
    if budget < 0 or budget > scores.shape[1]:
        raise ValueError("budget must be between zero and atom count")
    if not torch.isfinite(scores).all():
        raise ValueError("atom scores must be finite")
    mean_scores = scores.double().mean(0)
    return sorted(range(mean_scores.numel()), key=lambda index: (float(mean_scores[index]), index))[:budget]


def verify_layout_matches_bank_displacements(
    layout: list[dict[str, Any]],
    displacements: dict[str, torch.Tensor],
    bank: dict[str, torch.Tensor],
) -> int:
    validate_layout(layout)
    cursor = 0
    for entry in sorted(layout, key=lambda row: int(row["start"])):
        module = str(entry["module"])
        if module not in displacements:
            raise ValueError(f"layout module missing from displacement bank: {module}")
        delta = displacements[module].detach().cpu().coalesce()
        flat_indices = (delta.indices()[0] * delta.shape[1] + delta.indices()[1]).long()
        order = bank[f"{module}.indices"].long().argsort(stable=True)
        expected_indices = bank[f"{module}.indices"].long()[order]
        expected_directions = bank[f"{module}.directions"].long()[order]
        if not torch.equal(flat_indices, expected_indices):
            raise ValueError(f"coalesced coordinates differ from bank for {module}")
        if list(map(int, entry["indices"])) != expected_indices.tolist():
            raise ValueError(f"layout coordinates differ from bank for {module}")
        if list(map(int, entry["directions"])) != expected_directions.tolist():
            raise ValueError(f"layout directions differ from bank for {module}")
        if int(entry["start"]) != cursor or int(entry["stop"]) != cursor + flat_indices.numel():
            raise ValueError("layout ranges are not contiguous in displacement order")
        cursor += flat_indices.numel()
    validate_layout(layout, atom_count=cursor)
    return cursor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--calibration-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    manifest = json.loads(args.source_manifest.read_text())
    checked = validate_manifest(manifest)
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
    calibration_ids = load_calibration_inputs(args.calibration_inputs)

    args.output.mkdir(parents=True)
    device = torch.device("cuda:0")
    if args.max_cuda_memory_gib is not None:
        fraction = args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory
        if not 0 < fraction <= 1:
            raise ValueError("invalid CUDA allocator memory cap")
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    bank = load_file(str(bank_path), device="cpu")
    displacements = build_layer_displacements(modules, bank, checked["diagnostic_layers"], device=device)
    atom_count = verify_layout_matches_bank_displacements(metadata["layout"], displacements, bank)
    preparation_seconds = time.perf_counter() - started

    layout_by_module = {str(entry["module"]): entry for entry in metadata["layout"]}
    current = {"scores": None}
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
                current["scores"][int(entry["start"]):int(entry["stop"])] += values.detach().cpu().double()
                return gradient

            output.register_hook(backward)

        return forward_hook

    acquisition_started = time.perf_counter()
    segment_scores = []
    initial_segment_nll = []
    try:
        for module_name in layout_by_module:
            handles.append(modules[module_name].register_forward_hook(hook_for(module_name)))
        for row in calibration_ids:
            current["scores"] = torch.zeros(atom_count, dtype=torch.float64)
            ids = row.unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=ids, use_cache=False).logits
            loss = causal_shift_mean_nll(logits, ids)
            initial_segment_nll.append(float(loss.detach().cpu()))
            loss.backward()
            segment_scores.append(current["scores"].clone())
            current["scores"] = None
            del logits, loss
    finally:
        current["scores"] = None
        for handle in handles:
            handle.remove()
    atom_scores = torch.stack(segment_scores)
    acquisition_seconds = time.perf_counter() - acquisition_started
    ranking_started = time.perf_counter()
    global_ids = rank_lowest_mean_scores(atom_scores, 256)
    ranking_seconds = time.perf_counter() - ranking_started

    save_file({"atom_nll_scores": atom_scores.float()}, str(args.output / "atom_nll_scores.safetensors"))
    frozen = {
        "manifest_sha256": sha256_file(args.source_manifest),
        "response_sha256": sha256_file(response_path),
        "source_sha256": sha256_file(Path(__file__)),
        "coordinate_provenance_only": True,
        "calibration_inputs_sha256": sha256_file(args.calibration_inputs),
        "probe_bank_sha256": sha256_file(bank_path),
        "budget": 256,
        "selections": {"nll_gradient": {"global_ids": global_ids, "rule": "mean calibration NLL gradient, lowest first"}},
        "initial_segment_nll": initial_segment_nll,
        "selection_total_seconds": time.perf_counter() - started,
    }
    (args.output / "frozen_selection.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    receipt = {
        "scope": "receipt; no evaluation performed",
        "frozen_selection_sha256": sha256_file(args.output / "frozen_selection.json"),
        "atom_nll_scores_sha256": sha256_file(args.output / "atom_nll_scores.safetensors"),
    }
    (args.output / "audit.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    summary = {
        "protocol": {
            "responses": str(args.responses),
            "source_manifest": str(args.source_manifest),
            "probe": str(args.probe),
            "calibration_inputs": str(args.calibration_inputs),
            "anchor": checked["anchor"],
            "manifest_sha256": sha256_file(args.source_manifest),
            "response_sha256": sha256_file(response_path),
            "probe_bank_sha256": sha256_file(bank_path),
            "calibration_inputs_sha256": sha256_file(args.calibration_inputs),
            "source_sha256": sha256_file(Path(__file__)),
            "physical_gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "allocator_memory_cap_gib": args.max_cuda_memory_gib,
            "labels_used": False,
            "response_values_used_for_ranking": False,
            "candidate_materializations": 0,
            "checkpoint_exports": 0,
        },
        "atom_count": atom_count,
        "budget": 256,
        "selected_global_ids": global_ids,
        "initial_segment_nll": initial_segment_nll,
        "counts": {"forward_passes": 3, "backward_passes": 3, "calibration_target_tokens": 6141, "candidate_materializations": 0, "checkpoint_exports": 0},
        "timing_seconds": {"preparation": preparation_seconds, "gradient_acquisition": acquisition_seconds, "ranking": ranking_seconds, "total": time.perf_counter() - started},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "selected_global_ids"}, indent=2))


if __name__ == "__main__":
    main()
