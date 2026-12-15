"""Finite-horizon quantizer event (FHQE) pre-training probe.

This diagnostic predicts finite-step hard-round events from the initial
AutoRound quantizer state.  It does not train parent blocks or read validation,
oracle, or test quality during selection.  Historical oracle files, if used by
later analysis, must be read only after this probe has frozen its top-6 receipt.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from auto_round.wrapper import reshape_and_pad_tensor
from research_propagation.consumer_projection import project_symmetric_qdq_displacement_budget
from research_propagation.pre_generation_diagnostic import mean_repair_upper_bounds
from research_propagation.probe_exact_reachable_candidates import (
    capture_anchor_cotangents,
    capture_source_contexts,
    configure_w3_linears,
    tree_detach_to,
)
from research_propagation.probe_option_action_response import sha256_file
from research_propagation.probe_reachable_candidates import matched_riub_blocks, trainable_quantizer_entries
from research_propagation.probe_token_localized_code_repair import load_wiki_train_segments
from research_propagation.select_counterfactual_blocks import load_checkpoint


HORIZONS = (1, 8, 25, 50)
SELECTED_COUNT = 6
PEAK_LR = 1.0 / 50.0
ETA_MIN_RATIO = 0.05
QDQ_DISPLACEMENT_RATIO = 0.10
QDQ_SAMPLE_COUNT = 4096
QDQ_GRID_STEPS = 16
INVALID_SCORE_SENTINEL = -1.0e30


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def cosine_lr_schedule(steps: int = 50, *, peak_lr: float = PEAK_LR, eta_min_ratio: float = ETA_MIN_RATIO) -> list[float]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if peak_lr <= 0 or not 0 <= eta_min_ratio <= 1:
        raise ValueError("invalid cosine LR parameters")
    eta_min = peak_lr * eta_min_ratio
    return [
        eta_min + 0.5 * (peak_lr - eta_min) * (1.0 + math.cos(math.pi * step / steps))
        for step in range(steps)
    ]


def cumulative_horizon_lrs(horizons: tuple[int, ...] = HORIZONS, *, steps: int = 50, peak_lr: float = PEAK_LR, eta_min_ratio: float = ETA_MIN_RATIO) -> dict[int, float]:
    schedule = cosine_lr_schedule(steps, peak_lr=peak_lr, eta_min_ratio=eta_min_ratio)
    result = {}
    for horizon in horizons:
        if horizon <= 0 or horizon > steps:
            raise ValueError("horizon outside LR schedule")
        result[int(horizon)] = float(sum(schedule[:horizon]))
    return result


def stable_sign_direction(grad_a: torch.Tensor, grad_b: torch.Tensor) -> torch.Tensor:
    """Two-fold stable SignSGD direction: -sign(g) only where signs agree."""

    a = torch.as_tensor(grad_a, dtype=torch.float32)
    b = torch.as_tensor(grad_b, dtype=torch.float32)
    if a.shape != b.shape:
        raise ValueError("fold gradients must have matching shape")
    sign_a = torch.sign(a)
    sign_b = torch.sign(b)
    keep = (sign_a == sign_b) & (sign_a != 0)
    return torch.where(keep, -sign_a, torch.zeros_like(sign_a))


def sign_consistency_fraction(grad_a: torch.Tensor, grad_b: torch.Tensor) -> float:
    a = torch.sign(torch.as_tensor(grad_a, dtype=torch.float32))
    b = torch.sign(torch.as_tensor(grad_b, dtype=torch.float32))
    nonzero = (a != 0) | (b != 0)
    if not bool(nonzero.any()):
        return 0.0
    return float(((a == b) & (a != 0))[nonzero].float().mean())


def choose_horizon_by_reconstruction(rows: list[dict[str, Any]], horizons: tuple[int, ...] = HORIZONS) -> int:
    """Select the horizon with the smallest mean hard-round reconstruction loss."""

    if not rows:
        raise ValueError("nonempty horizon rows required")
    means = {}
    for horizon in horizons:
        values = [float(row["reconstruction_loss"]) for row in rows if int(row["horizon"]) == int(horizon)]
        if not values:
            raise ValueError(f"missing reconstruction rows for horizon {horizon}")
        means[int(horizon)] = sum(values) / len(values)
    return min(means, key=lambda horizon: (means[horizon], horizon))


def conservative_event_score(rows: list[dict[str, Any]], selected_horizon: int) -> float:
    """Return min-fold ΔC if both folds do not worsen reconstruction, else -inf."""

    selected = [row for row in rows if int(row["horizon"]) == int(selected_horizon)]
    if not selected:
        raise ValueError("selected horizon has no rows")
    if min(float(row["delta_reconstruction"]) for row in selected) < 0.0:
        return float("-inf")
    return min(float(row["delta_consumer"]) for row in selected)


def select_blocks_with_riub_fallback(scores: dict[int, float], riub_order: list[int], *, count: int = SELECTED_COUNT) -> dict[str, Any]:
    ranked_valid = sorted(
        [block for block, score in scores.items() if math.isfinite(float(score)) and float(score) > 0.0],
        key=lambda block: (-float(scores[block]), int(block)),
    )
    selected = ranked_valid[:count]
    fallback = []
    for block in riub_order:
        if len(selected) >= count:
            break
        if int(block) not in selected:
            selected.append(int(block))
            fallback.append(int(block))
    if len(selected) != count:
        raise ValueError("RIUB order could not fill selection budget")
    return {"selected_blocks": selected, "fhqe_blocks": ranked_valid[:count], "fallback_blocks": fallback, "fallback_count": len(fallback), "riub_fallback_count": len(fallback)}


def score_block_events(block_rows: dict[int, list[dict[str, Any]]], riub_order: list[int], *, count: int = SELECTED_COUNT) -> dict[str, Any]:
    per_block = {}
    for block, rows in block_rows.items():
        horizon = choose_horizon_by_reconstruction(rows)
        per_block[int(block)] = {"selected_horizon": horizon, "score": conservative_event_score(rows, horizon)}
    selection = select_blocks_with_riub_fallback({block: row["score"] for block, row in per_block.items()}, riub_order, count=count)
    return {"per_block": per_block, **selection}


def block_summary_rows(
    per_block: dict[int, dict[str, Any]],
    riub_values: list[float],
    local_error_values: dict[int, float],
    reconstruction_norm_values: dict[int, float],
) -> list[dict[str, Any]]:
    rows = []
    for block in range(len(riub_values)):
        score = float(per_block.get(block, {}).get("score", float("-inf")))
        valid = math.isfinite(score) and score > 0.0
        rows.append({
            "block": block,
            "acquisition_score": score if valid else INVALID_SCORE_SENTINEL,
            "fhqe_score_invalid": not valid,
            "selected_horizon": per_block.get(block, {}).get("selected_horizon"),
            "repair_upper_bound_mean": float(riub_values[block]),
            "reconstruction_norm_mean": float(reconstruction_norm_values.get(block, local_error_values.get(block, 0.0))),
            "local_error_mse": float(local_error_values.get(block, 0.0)),
        })
    return rows


def build_evaluator_summary_payload(
    *,
    selected: dict[str, Any],
    rows: list[dict[str, Any]],
    elapsed_seconds: float,
    configuration: dict[str, Any] | None = None,
    audit_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "method": "FHQE-stable-first-passage-v1",
        "configuration": {"selected_count": SELECTED_COUNT, **(configuration or {})},
        "selected_blocks": [int(block) for block in selected["selected_blocks"]],
        "selection": {
            "selected_blocks": [int(block) for block in selected["selected_blocks"]],
            "fhqe_blocks": [int(block) for block in selected.get("fhqe_blocks", [])],
            "riub_fallback_blocks": [int(block) for block in selected.get("fallback_blocks", [])],
            "riub_fallback_count": int(selected.get("riub_fallback_count", selected.get("fallback_count", 0))),
        },
        "elapsed_seconds": float(elapsed_seconds),
        "audit": {
            "optimizer_updates_executed": 0,
            "model_checkpoint_written": False,
            **(audit_extra or {}),
        },
        "validation_or_test_input": None,
        "summary": rows,
    }


def accumulate_linear_imatrix_from_contexts(block: torch.nn.Module, source_records: list[dict[str, Any]], *, device: torch.device) -> dict[str, torch.Tensor]:
    """Accumulate per-input-channel imatrix on all direct Linear layers.

    The imatrix attribute is set on each Linear before algorithm-extension
    wrapping so WrapperLinearV2's scale search sees the same two-fold source
    context used by candidate generation.
    """

    handles = []
    accum: dict[str, torch.Tensor] = {}

    def hook_for(name: str):
        def hook(module, inputs, _output):
            x = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
            squared = x.detach().reshape(-1, x.shape[-1]).float().square().sum(0).cpu()
            accum[name] = squared if name not in accum else accum[name] + squared
            module.imatrix = accum[name].to(next(module.parameters()).device)
        return hook

    try:
        for name, module in block.named_modules():
            if type(module) is torch.nn.Linear:
                handles.append(module.register_forward_hook(hook_for(name)))
        if not handles:
            raise ValueError("block has no torch.nn.Linear layers for imatrix accumulation")
        block.eval()
        with torch.inference_mode():
            for record in source_records:
                args = tree_detach_to(record["args"], device)
                kwargs = tree_detach_to(record["kwargs"], device)
                block(*args, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if not accum:
        raise RuntimeError("no imatrix was accumulated")
    return accum


def wrapped_block_with_imatrix(source_block: torch.nn.Module, source_records: list[dict[str, Any]], *, device: torch.device, bits: int = 3, group_size: int = 128) -> torch.nn.Module:
    from auto_round.alg_ext import wrapper_block_v2

    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    configure_w3_linears(block, bits=bits, group_size=group_size)
    accumulate_linear_imatrix_from_contexts(block, source_records, device=device)
    wrapper_block_v2(block, enable_minmax_tuning=True, enable_norm_bias_tuning=False, enable_torch_compile=False, device=device)
    return block


def align_qdq_weight_and_importance(orig_layer: torch.nn.Module, value: torch.Tensor, importance: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    weight = orig_layer.weight.detach()
    group_size = int(getattr(orig_layer, "group_size", 128))
    weight_reshape = reshape_and_pad_tensor(weight, group_size)
    if weight_reshape.shape != value.shape and weight_reshape.ndim == 2 and value.ndim == 2 and weight_reshape.shape[0] == value.shape[0] and weight_reshape.shape[1] < value.shape[1]:
        weight_reshape = F.pad(weight_reshape, (0, value.shape[1] - weight_reshape.shape[1]))
    transposed = False
    if weight_reshape.shape != value.shape and weight.ndim == 2:
        candidate = reshape_and_pad_tensor(weight.t(), group_size)
        if candidate.shape != value.shape and candidate.ndim == 2 and value.ndim == 2 and candidate.shape[0] == value.shape[0] and candidate.shape[1] < value.shape[1]:
            candidate = F.pad(candidate, (0, value.shape[1] - candidate.shape[1]))
        if candidate.shape == value.shape:
            weight_reshape = candidate
            transposed = True
    if weight_reshape.shape != value.shape:
        raise RuntimeError(f"cannot align QDQ weight shape {tuple(weight_reshape.shape)} with rounding {tuple(value.shape)}")
    if importance is None or transposed:
        return weight_reshape, None, transposed
    importance = importance.detach().float()
    padded_width = weight_reshape.numel() // weight.shape[0]
    if padded_width > importance.numel():
        importance = F.pad(importance, (0, padded_width - importance.numel()))
    return weight_reshape, importance.to(weight_reshape.device), transposed


def quantizer_parameter_gradients(block: torch.nn.Module, loss: torch.Tensor, *, retain_graph: bool = False) -> dict[str, torch.Tensor]:
    entries = trainable_quantizer_entries(block)
    if not entries:
        raise RuntimeError("wrapped block exposed no trainable quantizer variables")
    grads = torch.autograd.grad(loss, tuple(entry[2] for entry in entries), retain_graph=retain_graph, allow_unused=True)
    return {
        name: (torch.zeros_like(parameter) if grad is None else grad.detach())
        for (name, _group, parameter), grad in zip(entries, grads)
    }


def quantizer_parameter_signs(block: torch.nn.Module, loss: torch.Tensor) -> dict[str, torch.Tensor]:
    return {name: torch.sign(grad).to(torch.int8).cpu() for name, grad in quantizer_parameter_gradients(block, loss, retain_graph=False).items()}


def stable_direction_from_fold_gradients(grad_a: dict[str, torch.Tensor], grad_b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if set(grad_a) != set(grad_b):
        raise ValueError("fold gradient parameter sets differ")
    return {name: stable_sign_direction(grad_a[name], grad_b[name]) for name in sorted(grad_a)}


def snapshot_quantizer_parameters(block: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, _group, parameter in trainable_quantizer_entries(block)}


def restore_quantizer_parameters(block: torch.nn.Module, snapshot: dict[str, torch.Tensor]) -> None:
    entries = {name: parameter for name, _group, parameter in trainable_quantizer_entries(block)}
    if set(entries) != set(snapshot):
        raise ValueError("quantizer snapshot parameter set mismatch")
    with torch.no_grad():
        for name, value in snapshot.items():
            entries[name].copy_(value.to(entries[name].device))


def apply_virtual_direction(block: torch.nn.Module, base: dict[str, torch.Tensor], direction: dict[str, torch.Tensor], alpha: float) -> None:
    entries = {name: parameter for name, _group, parameter in trainable_quantizer_entries(block)}
    if set(entries) != set(base) or set(entries) != set(direction):
        raise ValueError("virtual direction parameter set mismatch")
    with torch.no_grad():
        for name, parameter in entries.items():
            parameter.copy_(base[name].to(parameter.device) + float(alpha) * direction[name].to(parameter.device, dtype=parameter.dtype))


def project_wrapped_block_qdq(block: torch.nn.Module, *, ratio: float = QDQ_DISPLACEMENT_RATIO, sample_count: int = QDQ_SAMPLE_COUNT, grid_steps: int = QDQ_GRID_STEPS) -> list[dict[str, Any]]:
    """Apply per-layer QDQ projection in-place to supported WrapperLinearV2 layers."""

    diagnostics = []
    for module_name, module in block.named_modules():
        if not hasattr(module, "orig_layer") or not hasattr(module, "params"):
            continue
        orig_layer = module.orig_layer
        if not hasattr(orig_layer, "weight") or "value" not in module.params or "max_scale" not in module.params:
            continue
        value = module.params["value"]
        max_scale = module.params["max_scale"]
        importance = getattr(orig_layer, "_qdq_input_importance", None)
        if importance is None:
            importance = getattr(orig_layer, "imatrix", None)
        weight, importance, transposed = align_qdq_weight_and_importance(orig_layer, value, importance)
        result = project_symmetric_qdq_displacement_budget(
            weight,
            value,
            max_scale,
            init_scale=getattr(module, "init_scale", 1.0),
            bits=int(getattr(orig_layer, "bits", 3)),
            max_displacement_ratio=ratio,
            sample_count=sample_count,
            grid_steps=grid_steps,
            importance=None if importance is None else importance.detach().float().to(weight.device),
        )
        diagnostics.append({"module": module_name, "transposed_weight_layout": transposed, **result.__dict__})
    return diagnostics


def reconstruction_for_source_fold(block: torch.nn.Module, source_record: dict[str, Any], *, device: torch.device, create_graph: bool) -> dict[str, torch.Tensor | float]:
    def compute() -> tuple[torch.Tensor, torch.Tensor]:
        args = tree_detach_to(source_record["args"], device)
        kwargs = tree_detach_to(source_record["kwargs"], device)
        target_ = tree_detach_to(source_record["source_output"], device).float()
        output = block(*args, **kwargs)
        hidden_ = output[0] if isinstance(output, tuple) else output
        return hidden_.float(), target_

    if create_graph:
        hidden, target = compute()
    else:
        with torch.no_grad():
            hidden, target = compute()
    if hidden.shape != target.shape:
        raise ValueError("block output and source target shapes differ")
    reconstruction = F.smooth_l1_loss(hidden, target, beta=1.0, reduction="mean")
    result: dict[str, torch.Tensor | float] = {"reconstruction_loss": float(reconstruction.detach())}
    if create_graph:
        result["reconstruction_tensor"] = reconstruction
    return result


def consumer_for_anchor_fold(block: torch.nn.Module, anchor_record: dict[str, Any], *, device: torch.device) -> float:
    with torch.no_grad():
        args = tree_detach_to(anchor_record["args"], device)
        kwargs = tree_detach_to(anchor_record["kwargs"], device)
        cotangent = tree_detach_to(anchor_record["gradient"], device).float()
        output = block(*args, **kwargs)
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.float()
    if hidden.shape != cotangent.shape:
        raise ValueError("anchor-context block output and cotangent shapes differ")
    return float((-(hidden * cotangent).sum()).detach())


def require_finite(value: float, *, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def measure_fold(block: torch.nn.Module, source_record: dict[str, Any], anchor_record: dict[str, Any], *, device: torch.device, create_graph: bool = False) -> dict[str, torch.Tensor | float]:
    result = reconstruction_for_source_fold(block, source_record, device=device, create_graph=create_graph)
    result["consumer_response"] = consumer_for_anchor_fold(block, anchor_record, device=device)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--riub-diagnostic", type=Path, required=True)
    parser.add_argument("--max-cuda-memory-gib", type=float, default=16.0)
    parser.add_argument(
        "--save-autograd-on-cpu",
        action="store_true",
        help=(
            "Store tensors saved by the two full-anchor backward passes on CPU. "
            "This changes memory placement, not the forward/backward objective."
        ),
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU required")
    started = time.perf_counter()
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(min(args.max_cuda_memory_gib * 1024**3 / torch.cuda.get_device_properties(device).total_memory, 1.0), device=device)
    torch.cuda.reset_peak_memory_stats()
    source = AutoModelForCausalLM.from_pretrained(args.source_model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    input_ids = load_wiki_train_segments(str(args.anchor), segments=2, seqlen=2048)
    construction_input_sha256 = hashlib.sha256(input_ids.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    source_contexts = []
    for row in input_ids:
        source_contexts.append(capture_source_contexts(source, row.unsqueeze(0).to(device)))
    source.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    anchor, _wrapper = load_checkpoint(str(args.anchor), loader="transformers", dtype=torch.bfloat16, device=device, gptq_backend="torch")
    anchor.eval()
    anchor_contexts = []
    nll = []
    for row in input_ids:
        saved_tensor_context = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if args.save_autograd_on_cpu
            else nullcontext()
        )
        with saved_tensor_context:
            loss, records = capture_anchor_cotangents(
                anchor, row.unsqueeze(0).to(device)
            )
        anchor_contexts.append(records)
        nll.append(loss)
    depth = len(source.model.layers)
    riub_json = json.loads(args.riub_diagnostic.read_text())
    riub_values = mean_repair_upper_bounds(riub_json["records"])
    if len(riub_values) != depth:
        raise ValueError("RIUB diagnostic depth does not match model depth")
    riub = matched_riub_blocks(args.riub_diagnostic, SELECTED_COUNT, depth)
    horizon_lrs = cumulative_horizon_lrs()
    block_rows: dict[int, list[dict[str, Any]]] = {}
    metrics: dict[str, torch.Tensor] = {}
    projection_failures = []
    local_error_values: dict[int, float] = {}
    reconstruction_norm_values: dict[int, float] = {}
    for block_index, source_block in enumerate(source.model.layers):
        block_started = time.perf_counter()
        fold_records = [source_contexts[0][block_index], source_contexts[1][block_index]]
        block = wrapped_block_with_imatrix(source_block, fold_records, device=device)
        base = snapshot_quantizer_parameters(block)
        fold_grads = []
        baseline = []
        for fold in (0, 1):
            restore_quantizer_parameters(block, base)
            result = measure_fold(block, source_contexts[fold][block_index], anchor_contexts[fold][block_index], device=device, create_graph=True)
            signs = quantizer_parameter_signs(block, result["reconstruction_tensor"])
            fold_grads.append(signs)
            baseline.append({
                "reconstruction_loss": require_finite(result["reconstruction_loss"], name="baseline reconstruction_loss"),
                "consumer_response": require_finite(result["consumer_response"], name="baseline consumer_response"),
            })
            del result
        local_error_values[block_index] = sum(float(row["reconstruction_loss"]) for row in baseline) / 2.0
        reconstruction_norm_values[block_index] = math.sqrt(max(local_error_values[block_index], 0.0))
        direction = stable_direction_from_fold_gradients(fold_grads[0], fold_grads[1])
        del fold_grads
        block_rows[block_index] = []
        for horizon, alpha in horizon_lrs.items():
            restore_quantizer_parameters(block, base)
            apply_virtual_direction(block, base, direction, alpha)
            qdq = project_wrapped_block_qdq(block)
            if any((not math.isfinite(float(row["projected_ratio"]))) or float(row["projected_ratio"]) > QDQ_DISPLACEMENT_RATIO + 1e-6 for row in qdq):
                projection_failures.append({"block": block_index, "horizon": horizon})
            for fold in (0, 1):
                result = measure_fold(block, source_contexts[fold][block_index], anchor_contexts[fold][block_index], device=device, create_graph=False)
                reconstruction = require_finite(result["reconstruction_loss"], name="virtual reconstruction_loss")
                consumer = require_finite(result["consumer_response"], name="virtual consumer_response")
                delta_r = require_finite(float(baseline[fold]["reconstruction_loss"]) - reconstruction, name="delta_reconstruction")
                delta_c = require_finite(consumer - float(baseline[fold]["consumer_response"]), name="delta_consumer")
                block_rows[block_index].append({
                    "block": block_index,
                    "fold": fold,
                    "horizon": horizon,
                    "reconstruction_loss": reconstruction,
                    "delta_reconstruction": delta_r,
                    "delta_consumer": delta_c,
                    "qdq_projection_count": len(qdq),
                })
        metrics[f"block_{block_index}_direction_nonzero"] = torch.tensor([sum(int((value != 0).sum()) for value in direction.values())], dtype=torch.long)
        del block
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        block_rows[block_index].append({"block": block_index, "fold": -1, "horizon": -1, "block_seconds": time.perf_counter() - block_started, "reconstruction_loss": 0.0, "delta_reconstruction": 0.0, "delta_consumer": 0.0})
    scored = score_block_events({block: [row for row in rows if int(row["horizon"]) in HORIZONS] for block, rows in block_rows.items()}, riub)
    if projection_failures:
        raise RuntimeError(f"QDQ projection hard failure before freeze: {projection_failures[:5]}")
    args.output.mkdir(parents=True)
    save_file(metrics, str(args.output / "metrics.safetensors"))
    rows = block_summary_rows(scored["per_block"], riub_values, local_error_values, reconstruction_norm_values)
    elapsed = time.perf_counter() - started
    payload = build_evaluator_summary_payload(
        selected=scored,
        rows=rows,
        elapsed_seconds=elapsed,
        configuration={
            "horizons": list(HORIZONS),
            "qdq_projection": {"ratio": QDQ_DISPLACEMENT_RATIO, "sample_count": QDQ_SAMPLE_COUNT, "grid_steps": QDQ_GRID_STEPS},
        },
        audit_extra={
            "source_model": str(args.source_model),
            "anchor": str(args.anchor),
            "source_config_sha256": sha256_file(args.source_model / "config.json"),
            "anchor_config_sha256": sha256_file(args.anchor / "config.json") if (args.anchor / "config.json").is_file() else None,
            "source_sha256": sha256_file(Path(__file__)),
            "construction_segments": [0, 1],
            "construction_input_sha256": construction_input_sha256,
            "candidate_checkpoints": 0,
            "training_updates": 0,
            "projection_failures": projection_failures,
            "initial_anchor_nll": nll,
            "counts": {
                "anchor_backward": 2,
                "full_source_forward": 2,
                "block_imatrix_forward": depth * 2,
                "block_gradient_forward_vjp": depth * 2,
                "baseline_anchor_forward": depth * 2,
                "virtual_source_forward": depth * len(HORIZONS) * 2,
                "virtual_anchor_forward": depth * len(HORIZONS) * 2,
            },
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "physical_gpu": visible,
            "gpu_count": torch.cuda.device_count(),
            "saved_autograd_tensors_on_cpu": args.save_autograd_on_cpu,
        },
    )
    debug_payload = {
        "protocol": {
            "source_model": str(args.source_model),
            "anchor": str(args.anchor),
            "source_config_sha256": sha256_file(args.source_model / "config.json"),
            "anchor_config_sha256": sha256_file(args.anchor / "config.json") if (args.anchor / "config.json").is_file() else None,
            "source_sha256": sha256_file(Path(__file__)),
            "candidate_checkpoints": 0,
            "training_updates": 0,
            "construction_segments": [0, 1],
            "horizons": list(HORIZONS),
            "qdq_projection": {"ratio": QDQ_DISPLACEMENT_RATIO, "sample_count": QDQ_SAMPLE_COUNT, "grid_steps": QDQ_GRID_STEPS},
        },
        "initial_anchor_nll": nll,
        "selection": scored,
        "projection_failures": projection_failures,
        "block_rows": block_rows,
        "counts": {"anchor_backward": 2, "source_forward": 2, "block_local_vjp_folds": depth * 2, "virtual_hard_round_forwards": depth * len(HORIZONS) * 2},
        "timing_seconds": {"total": elapsed},
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    with (args.output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    (args.output / "debug_details.json").write_text(json.dumps(debug_payload, indent=2) + "\n", encoding="utf-8")
    receipt = {
        "scope": "FHQE construction-only top6 freeze; no oracle or heldout quality input read",
        "summary_sha256": sha256_file(args.output / "summary.json"),
        "metrics_sha256": sha256_file(args.output / "metrics.safetensors"),
        "fallback_count": scored["riub_fallback_count"],
    }
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "summary"}, indent=2))


if __name__ == "__main__":
    main()
