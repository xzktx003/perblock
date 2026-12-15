"""First-token FP-alignment diagnostic for frozen task-CE code patches.

This diagnostic distinguishes ordinary task-gradient improvements from local FP
restoration effects.  It evaluates exact packed K/V patches and two fixed
first-token replacement probes.  It is not an upper bound and not a deployable
method.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from research_propagation.audit_code_atom_selection import (
    apply_selection_actions,
    build_selected_bank,
    restore_selection_actions,
    validate_sources,
)
from research_propagation.evaluate_code_atom_ppl import shifted_nll_sum_from_logits
from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.probe_token_localized_code_repair import (
    TARGET_COLUMN,
    direct_patched_module_forward,
    load_wiki_train_segments,
    materialize_patched_qweights,
    selected_modules_and_verify_column,
    validate_task_ce_selection,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint


SOURCE_FP_PATH = "/data01/datasets/Qwen3-4B-Instruct-2507"


def module_kind(name: str) -> str:
    if ".k_proj" in name:
        return "k"
    if ".v_proj" in name:
        return "v"
    raise ValueError(f"edited module is neither k_proj nor v_proj: {name}")


def filter_bank_by_kind(bank: dict[str, torch.Tensor], kind: str) -> dict[str, torch.Tensor]:
    if kind not in {"k", "v", "kv"}:
        raise ValueError("kind must be k, v, or kv")
    if kind == "kv":
        return dict(bank)
    result = {}
    for key, value in bank.items():
        module = key.rsplit(".", 1)[0]
        if module_kind(module) == kind:
            result[key] = value
    if not result:
        raise ValueError(f"no {kind}_proj coordinates selected")
    return result


def replace_first_token(output: torch.Tensor, replacement: torch.Tensor) -> torch.Tensor:
    if output.ndim < 3 or replacement.shape != output[:, :1, :].shape:
        raise ValueError("replacement must have shape [batch, 1, hidden]")
    return torch.cat([replacement.to(device=output.device, dtype=output.dtype), output[:, 1:, :]], dim=1)


def residual_alignment(anchor: torch.Tensor, patched: torch.Tensor, reference: torch.Tensor) -> dict[str, float]:
    anchor = anchor.detach().double().reshape(-1)
    patched = patched.detach().double().reshape(-1)
    reference = reference.detach().double().reshape(-1)
    if anchor.shape != patched.shape or anchor.shape != reference.shape:
        raise ValueError("alignment vectors must have matching shapes")
    if not torch.isfinite(anchor).all() or not torch.isfinite(patched).all() or not torch.isfinite(reference).all():
        raise ValueError("alignment vectors must be finite")
    step = patched - anchor
    target = reference - anchor
    step_norm = float(step.norm())
    target_norm = float(target.norm())
    cosine = 0.0 if step_norm == 0 or target_norm == 0 else float(torch.dot(step, target) / (step.norm() * target.norm()))
    before = target_norm
    after = float((patched - reference).norm())
    return {
        "cosine_to_reference_direction": cosine,
        "anchor_to_reference_norm": before,
        "patched_to_reference_norm": after,
        "residual_fraction_reduced": 0.0 if before == 0 else 1.0 - after / before,
        "squared_residual_fraction_reduced": 0.0 if before == 0 else 1.0 - (after / before)**2,
    }


def capture_first_token_io(
    model: torch.nn.Module,
    modules: dict[str, torch.nn.Module],
    module_names: list[str],
    input_ids: torch.Tensor,
    device: torch.device,
    *,
    capture_inputs: bool,
) -> dict[tuple[int, str], dict[str, torch.Tensor]]:
    records: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    current = {"segment": None}
    handles = []

    def hook_for(name: str):
        def hook(_module, inputs, output):
            row = {"output": output[:, :1, :].detach().cpu()}
            if capture_inputs:
                row["input"] = inputs[0][:, :1, :].detach().cpu()
            records[(int(current["segment"]), name)] = row
        return hook

    try:
        for name in module_names:
            handles.append(modules[name].register_forward_hook(hook_for(name)))
        with torch.inference_mode():
            for segment, row in enumerate(input_ids):
                current["segment"] = segment
                _ = model(input_ids=row.unsqueeze(0).to(device), use_cache=False).logits
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()
    return records


def fp_linear_first_token(fp_weights: dict[str, dict[str, torch.Tensor]], module: str, x: torch.Tensor) -> torch.Tensor:
    row = fp_weights[module]
    return F.linear(x.float(), row["weight"].float(), None if row.get("bias") is None else row["bias"].float())


def evaluate_plain(model: torch.nn.Module, input_ids: torch.Tensor, device: torch.device) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    segments = []
    with torch.inference_mode():
        for segment, row in enumerate(input_ids):
            ids = row.unsqueeze(0).to(device)
            logits = model(input_ids=ids, use_cache=False).logits
            nll, tokens = shifted_nll_sum_from_logits(logits, ids)
            total_nll += nll
            total_tokens += tokens
            segments.append({"segment": segment, "nll_sum": nll, "tokens": tokens,
                             "mean_nll": nll / tokens,
                             "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()})
    mean = total_nll / total_tokens
    return {"nll_sum": total_nll, "tokens": total_tokens, "mean_nll": mean, "ppl": float(math.exp(mean)), "segment_results": segments}


def evaluate_replacement(
    model: torch.nn.Module,
    modules: dict[str, torch.nn.Module],
    module_names: list[str],
    input_ids: torch.Tensor,
    device: torch.device,
    replacement_fn: Callable[[int, str, torch.Tensor, torch.Tensor], torch.Tensor],
) -> dict[str, Any]:
    current = {"segment": None}
    handles = []

    def hook_for(name: str):
        def hook(_module, inputs, output):
            replacement = replacement_fn(int(current["segment"]), name, inputs[0][:, :1, :], output[:, :1, :])
            return replace_first_token(output, replacement)
        return hook

    try:
        for name in module_names:
            handles.append(modules[name].register_forward_hook(hook_for(name)))
        total_nll = 0.0
        total_tokens = 0
        segments = []
        with torch.inference_mode():
            for segment, row in enumerate(input_ids):
                current["segment"] = segment
                ids = row.unsqueeze(0).to(device)
                logits = model(input_ids=ids, use_cache=False).logits
                nll, tokens = shifted_nll_sum_from_logits(logits, ids)
                total_nll += nll
                total_tokens += tokens
                segments.append({"segment": segment, "nll_sum": nll, "tokens": tokens,
                                 "mean_nll": nll / tokens,
                                 "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()})
        mean = total_nll / total_tokens
        return {"nll_sum": total_nll, "tokens": total_tokens, "mean_nll": mean,
                "ppl": float(math.exp(mean)), "segment_results": segments}
    finally:
        current["segment"] = None
        for handle in handles:
            handle.remove()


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
        'source_sha256': sha256_file(Path(__file__)), 'full_model_forwards': 32,
        'fp_capture_forwards': 4, 'anchor_capture_forwards': 4, 'state_forwards': 24,
        'additional_module_alignment_forwards': 56,
        'local_fp_arithmetic': 'CPU float32 linear, replacement cast to BF16',
        'selection_sha256': sha256_file(args.selection / 'frozen_selection.json')}, indent=2))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(16 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)

    fp_model = AutoModelForCausalLM.from_pretrained(SOURCE_FP_PATH, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    fp_modules = {name: module for name, module in fp_model.named_modules() if name.startswith("model.layers.")}
    selected_module_names = sorted({entry["module"] for entry in metadata["layout"] if any(int(entry["start"]) <= gid < int(entry["stop"]) for gid in selected_ids)})
    fp_records = capture_first_token_io(fp_model, fp_modules, selected_module_names, input_ids, device, capture_inputs=False)
    fp_weights = {name: {"weight": fp_modules[name].weight.detach().cpu(),
                         "bias": None if getattr(fp_modules[name], "bias", None) is None else fp_modules[name].bias.detach().cpu()}
                  for name in selected_module_names}
    del fp_modules, fp_model
    gc.collect()
    torch.cuda.empty_cache()

    model, _ = load_checkpoint(checked["anchor"], loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in model.named_modules() if name.startswith("model.layers.") and hasattr(module, "qweight")}
    selected_modules_and_verify_column(metadata["layout"], selected_ids, modules, target_column=TARGET_COLUMN)
    bank = build_selected_bank(metadata["layout"], selected_ids)
    kv_bank = filter_bank_by_kind(bank, "kv")
    k_bank = filter_bank_by_kind(bank, "k")
    v_bank = filter_bank_by_kind(bank, "v")
    patched_qweights, materialize_check = materialize_patched_qweights(modules, kv_bank, expected_group_size=128)
    anchor_io = capture_first_token_io(model, modules, sorted(patched_qweights), input_ids, device, capture_inputs=True)

    alignments = []
    for segment in range(input_ids.shape[0]):
        for name in sorted(patched_qweights):
            anchor_in = anchor_io[(segment, name)]["input"].to(device)
            captured_anchor_out = anchor_io[(segment, name)]["output"]
            with torch.inference_mode():
                anchor_out = modules[name].forward(anchor_in).detach().cpu()
                patched_out = direct_patched_module_forward(modules[name], patched_qweights[name], (anchor_in,)).detach().cpu()
            local_fp = fp_linear_first_token(fp_weights, name, anchor_in.cpu()).detach().cpu()
            fp_traj = fp_records[(segment, name)]["output"]
            alignments.append({"segment": segment, "module": name,
                               "anchor_single_token_kernel_max_difference": float((anchor_out.float()-captured_anchor_out.float()).abs().max()),
                               "local_fp": residual_alignment(anchor_out, patched_out, local_fp),
                               "fp_trajectory": residual_alignment(anchor_out, patched_out, fp_traj)})

    states: dict[str, Any] = {"anchor": evaluate_plain(model, input_ids, device)}
    for label, state_bank in (("kv_patch", kv_bank), ("k_only", k_bank), ("v_only", v_bank)):
        originals, checks = apply_selection_actions(modules, state_bank, expected_group_size=128)
        try:
            result = evaluate_plain(model, input_ids, device)
        finally:
            restore = restore_selection_actions(modules, originals)
        result["apply_checks"] = checks
        result["restore_check"] = restore
        states[label] = result

    module_names = sorted(patched_qweights)
    states["fp_trajectory_first_token"] = evaluate_replacement(
        model, modules, module_names, input_ids, device,
        lambda segment, name, _x, out: fp_records[(segment, name)]["output"].to(device=device, dtype=out.dtype),
    )
    states["local_fp_first_token"] = evaluate_replacement(
        model, modules, module_names, input_ids, device,
        lambda _segment, name, x, out: fp_linear_first_token(fp_weights, name, x.detach().cpu()).to(device=device, dtype=out.dtype),
    )
    summary = {"protocol": {"responses": str(args.responses), "selection": str(args.selection),
                             "source_manifest": str(args.source_manifest), "source_fp": SOURCE_FP_PATH,
                             "anchor": checked["anchor"], "target_column": TARGET_COLUMN,
                             "manifest_sha256": sha256_file(args.source_manifest),
                             "selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
                             "source_sha256": sha256_file(Path(__file__)), "checkpoint_exports": 0,
                             "diagnostic_not_upper_bound": True},
               "input_sha256": hashlib.sha256(input_ids.numpy().tobytes()).hexdigest(),
               "edited_modules": module_names, "materialize_check": materialize_check,
               "alignments": alignments, "states": states,
               "timing_seconds": {"total": time.perf_counter() - started},
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
               "scope": "diagnostic only: K/V split and first-token FP residual alignment; not a deployable method"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
