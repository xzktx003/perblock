"""Token-localized diagnostic for a frozen task-CE code patch.

This is not a deployable method.  It tests whether a frozen patch's Wiki-train
effect is concentrated at the anchor peak positions of input column 396 by
mixing exact patched module outputs at selected token positions only.  No linear
delta approximation or checkpoint export is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    restore_selection_actions,
    validate_layout,
    validate_sources,
)
from research_propagation.evaluate_code_atom_ppl import shifted_nll_sum_from_logits
from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.select_counterfactual_blocks import load_checkpoint


TARGET_COLUMN = 396


def validate_task_ce_selection(frozen: dict[str, Any]) -> list[int]:
    selections = frozen.get("selections")
    if not isinstance(selections, dict) or set(selections) != {"task_ce_gradient"}:
        raise ValueError("token-localized diagnostic only accepts rule task_ce_gradient")
    ids = [int(value) for value in selections["task_ce_gradient"].get("global_ids", [])]
    if len(ids) != 256 or len(set(ids)) != 256 or any(value < 0 for value in ids):
        raise ValueError("task_ce_gradient must contain exactly 256 unique nonnegative ids")
    return ids


def selected_modules_and_verify_column(
    layout: list[dict[str, Any]],
    selected_ids: list[int],
    modules: dict[str, torch.nn.Module],
    *,
    target_column: int = TARGET_COLUMN,
) -> dict[str, list[int]]:
    validate_layout(layout)
    by_module: dict[str, list[int]] = {}
    for global_id in selected_ids:
        match = None
        for entry in layout:
            if int(entry["start"]) <= global_id < int(entry["stop"]):
                match = entry
                offset = global_id - int(entry["start"])
                break
        if match is None:
            raise ValueError(f"selected id {global_id} is outside layout")
        module_name = str(match["module"])
        if module_name not in modules:
            raise ValueError(f"selected module missing from model: {module_name}")
        flat_index = int(match["indices"][offset])
        col = flat_index % int(modules[module_name].infeatures)
        if col != target_column:
            raise ValueError(f"selected coordinate {global_id} in {module_name} uses column {col}, not {target_column}")
        by_module.setdefault(module_name, []).append(global_id)
    return by_module


def load_wiki_train_segments(anchor: str, *, segments: int = 4, seqlen: int = 2048) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(anchor)
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tokenizer("\n\n".join(data["text"]), return_tensors="pt", add_special_tokens=False).input_ids[:, :segments * seqlen]
    if ids.shape[1] != segments * seqlen:
        raise ValueError("insufficient Wiki train tokens for token-localized diagnostic")
    return ids.reshape(segments, seqlen).contiguous()


def materialize_patched_qweights(
    modules: dict[str, torch.nn.Module],
    bank: dict[str, torch.Tensor],
    *,
    expected_group_size: int = 128,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    originals, apply_checks = apply_selection_actions(modules, bank, expected_group_size=expected_group_size)
    try:
        patched = {name: modules[name].qweight.detach().cpu().clone() for name in originals}
    finally:
        restore_check = restore_selection_actions(modules, originals)
    return patched, {"apply_checks": apply_checks, "restore_check": restore_check}


def direct_patched_module_forward(module: torch.nn.Module, patched_qweight: torch.Tensor, inputs: tuple[Any, ...]) -> torch.Tensor:
    original = module.qweight.detach().clone()
    try:
        with torch.no_grad():
            module.qweight.copy_(patched_qweight.to(module.qweight.device))
        return module.forward(*inputs)
    finally:
        with torch.no_grad():
            module.qweight.copy_(original)


def mix_outputs(original: torch.Tensor, patched: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
    if original.shape != patched.shape:
        raise ValueError("original and patched outputs must have the same shape")
    while token_mask.ndim < original.ndim:
        token_mask = token_mask.unsqueeze(-1)
    return torch.where(token_mask.to(device=original.device, dtype=torch.bool), patched, original)


def collect_peak_masks(
    model: torch.nn.Module,
    modules: dict[str, torch.nn.Module],
    edited_modules: list[str],
    input_ids: torch.Tensor,
    device: torch.device,
) -> tuple[dict[tuple[int, str], torch.Tensor], list[dict[str, Any]]]:
    masks: dict[tuple[int, str], torch.Tensor] = {}
    records: list[dict[str, Any]] = []
    current = {"segment": None}
    handles = []

    def hook_for(name: str):
        def hook(_module, inputs, _output):
            hidden = inputs[0].detach()
            values = hidden[..., TARGET_COLUMN].abs()
            peak = values.argmax(dim=1)
            mask = torch.zeros(values.shape, dtype=torch.bool, device=values.device)
            mask.scatter_(1, peak[:, None], True)
            segment = int(current["segment"])
            masks[(segment, name)] = mask.detach().cpu()
            records.append({"segment": segment, "module": name, "peak_indices": [int(x) for x in peak.detach().cpu()]})
        return hook

    try:
        for name in edited_modules:
            handles.append(modules[name].register_forward_hook(hook_for(name)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    return masks, records


def evaluate_state(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    state: str,
    modules: dict[str, torch.nn.Module] | None = None,
    patched_qweights: dict[str, torch.Tensor] | None = None,
    peak_masks: dict[tuple[int, str], torch.Tensor] | None = None,
) -> dict[str, Any]:
    handles = []
    current = {"segment": None}

    if state in {"allmask", "peak", "nonpeak"}:
        assert modules is not None and patched_qweights is not None and peak_masks is not None

        def hook_for(name: str):
            def hook(module, inputs, output):
                patched = direct_patched_module_forward(module, patched_qweights[name], inputs)
                segment = int(current["segment"])
                if state == "allmask":
                    mask = torch.ones(output.shape[:2], dtype=torch.bool, device=output.device)
                else:
                    peak = peak_masks[(segment, name)].to(output.device)
                    mask = peak if state == "peak" else ~peak
                return mix_outputs(output, patched, mask)
            return hook

        for name in sorted(patched_qweights):
            handles.append(modules[name].register_forward_hook(hook_for(name)))

    segment_results = []
    total_nll = 0.0
    total_tokens = 0
    try:
        with torch.inference_mode():
            for segment, row in enumerate(input_ids):
                current["segment"] = segment
                ids = row.unsqueeze(0).to(device)
                logits = model(input_ids=ids, use_cache=False).logits
                nll_sum, tokens = shifted_nll_sum_from_logits(logits, ids)
                total_nll += nll_sum
                total_tokens += tokens
                segment_results.append({"segment": segment, "tokens": tokens, "nll_sum": nll_sum,
                                        "mean_nll": nll_sum / tokens,
                                        "logits_sha256": hashlib.sha256(logits.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest(),
                                        "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()})
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    mean_nll = total_nll / total_tokens
    return {"state": state, "segments": len(segment_results), "tokens": total_tokens,
            "nll_sum": total_nll, "mean_nll": mean_nll, "segment_results": segment_results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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
    frozen = json.loads((args.selection / "frozen_selection.json").read_text())
    validate_sources(args.responses, args.selection, args.source_manifest, metadata, frozen, expected_budget=256)
    selected_ids = validate_task_ce_selection(frozen)
    args.output.mkdir(parents=True)
    (args.output / 'protocol.json').write_text(json.dumps({
        'started_at_unix': time.time(), 'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
        'source_sha256': sha256_file(Path(__file__)), 'model_forward_count': 24,
        'mask_capture_forwards': 4, 'evaluation_forwards': 20,
        'train_segments': [0, 1, 2, 3], 'selection': str(args.selection),
        'frozen_selection_sha256': sha256_file(args.selection / 'frozen_selection.json')}, indent=2))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(16 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    selected_modules_and_verify_column(metadata["layout"], selected_ids, modules, target_column=TARGET_COLUMN)
    bank = build_selected_bank(metadata["layout"], selected_ids)
    patched_qweights, materialize_check = materialize_patched_qweights(modules, bank, expected_group_size=128)
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    peak_masks, peak_records = collect_peak_masks(model, modules, sorted(patched_qweights), input_ids, device)

    results: dict[str, Any] = {}
    results["anchor"] = evaluate_state(model, input_ids, device, state="anchor")
    originals, _checks = apply_selection_actions(modules, bank, expected_group_size=128)
    try:
        results["fullpatch"] = evaluate_state(model, input_ids, device, state="fullpatch")
    finally:
        restore_full = restore_selection_actions(modules, originals)
    results["allmask"] = evaluate_state(model, input_ids, device, state="allmask", modules=modules, patched_qweights=patched_qweights, peak_masks=peak_masks)
    results["peak_only"] = evaluate_state(model, input_ids, device, state="peak", modules=modules, patched_qweights=patched_qweights, peak_masks=peak_masks)
    results["nonpeak_only"] = evaluate_state(model, input_ids, device, state="nonpeak", modules=modules, patched_qweights=patched_qweights, peak_masks=peak_masks)
    allmask_matches = [a["logits_sha256"] == b["logits_sha256"] for a, b in zip(results["fullpatch"]["segment_results"], results["allmask"]["segment_results"])]
    summary = {"protocol": {"responses": str(args.responses), "selection": str(args.selection),
                             "source_manifest": str(args.source_manifest), "anchor": checked["anchor"],
                             "manifest_sha256": sha256_file(args.source_manifest),
                             "frozen_selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
                             "source_sha256": sha256_file(Path(__file__)), "target_column": TARGET_COLUMN,
                             "wiki_train_segments": "train[0:4]", "cuda_memory_cap_gib": 16,
                             "checkpoint_exports": 0, "deployable_method": False},
               "input_sha256": hashlib.sha256(input_ids.numpy().tobytes()).hexdigest(),
               "peak_records": peak_records, "states": results,
               "allmask_matches_fullpatch_per_segment": allmask_matches,
               "materialize_check": materialize_check, "fullpatch_restore_check": restore_full,
               "timing_seconds": {"total": time.perf_counter() - started},
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "scope": "diagnostic only: exact module-output mixing at anchor-frozen token masks; not deployable"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not all(allmask_matches):
        raise RuntimeError('dual-forward logits differ from physical full patch; diagnostic invalid')
    print(json.dumps({key: value for key, value in summary.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
