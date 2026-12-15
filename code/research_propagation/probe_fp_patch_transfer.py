"""Transfer frozen quant-code real ΔW onto the FP source model.

This diagnostic applies the exact real-valued BF16 dequantized displacement
implied by the anchor W3 code edits to the corresponding FP weights.  It never
interprets integer +/-1 as an FP step, and it is not a quantization method or a
quality benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time
from typing import Any
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from research_propagation.audit_code_atom_selection import build_selected_bank, validate_sources
from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.compose_gptq_blocks import TensorStore
from research_propagation.evaluate_code_atom_ppl import shifted_nll_sum_from_logits
from research_propagation.probe_first_token_fp_alignment import SOURCE_FP_PATH, filter_bank_by_kind
from research_propagation.probe_option_action_response import sha256_file, validate_manifest
from research_propagation.probe_option_action_response import sparse_action_displacement
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments, validate_task_ce_selection


def dense_displacements(displacements: dict[str, torch.Tensor], bank: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {}
    for key in bank:
        if not key.endswith(".indices"):
            continue
        module = key[:-8]
        if module not in displacements:
            raise ValueError(f"missing displacement for selected module {module}")
        result[module] = displacements[module].detach().cpu().to_dense().to(torch.float32)
    return result


def selected_modules_verify_column_from_layout(
    layout: list[dict[str, Any]],
    selected_ids: list[int],
    modules: dict[str, torch.nn.Module],
    *,
    target_column: int = 396,
) -> None:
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
            raise ValueError(f"selected module missing from FP model: {module_name}")
        width = int(getattr(modules[module_name], "infeatures", getattr(modules[module_name], "in_features", -1)))
        if width <= 0:
            raise ValueError(f"cannot resolve input width for {module_name}")
        col = int(match["indices"][offset]) % width
        if col != target_column:
            raise ValueError(f"selected coordinate {global_id} in {module_name} uses column {col}, not {target_column}")


def selected_sparse_displacements(anchor_modules: dict[str, torch.nn.Module], bank: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    result = {}
    for key in bank:
        if not key.endswith(".indices"):
            continue
        module = key[:-8]
        result[module] = sparse_action_displacement(
            anchor_modules[module], bank[f"{module}.indices"], bank[f"{module}.directions"], device="cpu"
        )
    return result


def load_anchor_quant_modules_cpu(anchor_root: Path, module_names: list[str]) -> dict[str, Any]:
    modules: dict[str, Any] = {}
    with ExitStack() as stack:
        store = TensorStore(anchor_root, stack)
        for name in module_names:
            qweight = store.tensor(f"{name}.qweight")
            qzeros = store.tensor(f"{name}.qzeros")
            scales = store.tensor(f"{name}.scales")
            codes = unpack_weight_codes(qweight)
            modules[name] = SimpleNamespace(
                qweight=qweight,
                qzeros=qzeros,
                scales=scales,
                bits=3,
                group_size=128,
                outfeatures=int(codes.shape[0]),
                infeatures=int(codes.shape[1]),
            )
            if f'{name}.g_idx' in store.weight_map:
                modules[name].g_idx = store.tensor(f'{name}.g_idx')
    return modules


def apply_real_deltas_to_fp(
    modules: dict[str, torch.nn.Module],
    deltas: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    originals: dict[str, torch.Tensor] = {}
    records: list[dict[str, Any]] = []
    try:
        for name, delta in sorted(deltas.items()):
            module = modules[name]
            originals[name] = module.weight.detach().cpu().clone()
            before = module.weight.detach().cpu().float()
            requested = delta.to(before.dtype)
            patched = (before + requested).to(torch.bfloat16).to(before.dtype)
            effective = patched - before
            with torch.no_grad():
                module.weight.copy_(patched.to(device=module.weight.device, dtype=module.weight.dtype))
            discrepancy = effective - requested
            records.append({
                "module": name,
                "nonzero_delta_count": int((requested != 0).sum()),
                "requested_delta_l2": float(requested.double().norm()),
                "effective_delta_l2": float(effective.double().norm()),
                "cast_discrepancy_l2": float(discrepancy.double().norm()),
                "max_abs_cast_discrepancy": float(discrepancy.abs().max()),
            })
        return originals, records
    except Exception:
        restore_fp_weights(modules, originals)
        raise


def restore_fp_weights(modules: dict[str, torch.nn.Module], originals: dict[str, torch.Tensor]) -> dict[str, Any]:
    with torch.no_grad():
        for name, tensor in originals.items():
            modules[name].weight.copy_(tensor.to(device=modules[name].weight.device, dtype=modules[name].weight.dtype))
            if not torch.equal(modules[name].weight.detach().cpu(), tensor.to(modules[name].weight.dtype).cpu()):
                raise RuntimeError(f"FP weight restoration failed for {name}")
    return {"fp_weight_tensors_restored": len(originals), "verified_equal": True}


def evaluate_wiki_segments(model: torch.nn.Module, input_ids: torch.Tensor, device: torch.device) -> dict[str, Any]:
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
            segments.append({"segment": segment, "nll_sum": nll, "tokens": tokens, "mean_nll": nll / tokens,
                             "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()})
    mean = total_nll / total_tokens
    return {"nll_sum": total_nll, "tokens": total_tokens, "mean_nll": mean, "ppl": float(math.exp(mean)), "segment_results": segments}


def evaluate_with_delta_state(
    model: torch.nn.Module,
    modules: dict[str, torch.nn.Module],
    deltas: dict[str, torch.Tensor],
    input_ids: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    originals: dict[str, torch.Tensor] = {}
    try:
        originals, delta_records = apply_real_deltas_to_fp(modules, deltas)
        result = evaluate_wiki_segments(model, input_ids, device)
    finally:
        restore = restore_fp_weights(modules, originals)
    result["delta_records"] = delta_records
    result["restore_check"] = restore
    return result


def negate_deltas(deltas: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: -delta for name, delta in deltas.items()}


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
        'source_sha256': sha256_file(Path(__file__)), 'full_model_forwards': 16,
        'selection_sha256': sha256_file(args.selection / 'frozen_selection.json'),
        'memory_cap_gib': 16, 'train_segments': [0, 1, 2, 3]}, indent=2))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(16 * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()

    fp_model = AutoModelForCausalLM.from_pretrained(SOURCE_FP_PATH, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    fp_modules = {name: module for name, module in fp_model.named_modules() if name.startswith("model.layers.") and hasattr(module, "weight")}
    # Reuse FP modules only as shape carriers for dequantized sparse displacement construction;
    # qweight/qzeros/scales come from the anchor response/probe artifacts.
    selected_modules_verify_column_from_layout(metadata["layout"], selected_ids, fp_modules, target_column=396)
    full_bank = build_selected_bank(metadata["layout"], selected_ids)
    anchor_bank = load_file(str(Path(metadata["protocol"]["probe"]) / "sparse_action_coordinates.safetensors"), device="cpu") if "probe" in metadata.get("protocol", {}) else None
    if anchor_bank is None:
        raise ValueError("response metadata protocol.probe is required to rebuild anchor ΔW")
    anchor_modules = load_anchor_quant_modules_cpu(Path(checked["anchor"]), sorted({key[:-8] for key in full_bank if key.endswith(".indices")}))
    displacements = selected_sparse_displacements(anchor_modules, full_bank)
    kv_deltas = dense_displacements(displacements, full_bank)
    v_deltas = dense_displacements(displacements, filter_bank_by_kind(full_bank, "v"))
    input_ids = load_wiki_train_segments(checked["anchor"], segments=4, seqlen=2048)
    states = {
        "fp_anchor": evaluate_wiki_segments(fp_model, input_ids, device),
        "fp_plus_kv_delta": evaluate_with_delta_state(fp_model, fp_modules, kv_deltas, input_ids, device),
        "fp_plus_v_delta": evaluate_with_delta_state(fp_model, fp_modules, v_deltas, input_ids, device),
        "fp_minus_kv_delta": evaluate_with_delta_state(fp_model, fp_modules, negate_deltas(kv_deltas), input_ids, device),
    }
    summary = {"protocol": {"responses": str(args.responses), "selection": str(args.selection),
                             "source_manifest": str(args.source_manifest), "source_fp": SOURCE_FP_PATH,
                             "anchor": checked["anchor"], "manifest_sha256": sha256_file(args.source_manifest),
                             "selection_sha256": sha256_file(args.selection / "frozen_selection.json"),
                             "source_sha256": sha256_file(Path(__file__)), "checkpoint_exports": 0,
                             "scope": "transfer diagnostic only; real anchor BF16 dequant ΔW applied to FP weights"},
               "states": states, "input_sha256": hashlib.sha256(input_ids.numpy().tobytes()).hexdigest(),
               "timing_seconds": {"total": time.perf_counter() - started},
               "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "states"}, indent=2))


if __name__ == "__main__":
    main()
