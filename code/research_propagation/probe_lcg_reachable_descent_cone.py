#!/usr/bin/env python3
"""Collect RAUBA-compatible VJPs and score blocks with a robust LOQ descent cone.

This is a statistics-only acquisition probe: it does not update quantizer
parameters, save a candidate checkpoint, or read validation/test data.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from research_propagation.lcg_acquisition import (
    reachable_descent_cone_score,
    single_ray_descent_score,
)
from research_propagation.pafc_acquisition import parent_acceptance_feasibility
from research_propagation.safe_reachable_cone import safe_reachable_descent_cone_score
from research_propagation.pre_generation_diagnostic import hidden
from research_propagation.probe_exact_reachable_candidates import (
    capture_anchor_cotangents,
    capture_source_contexts,
    configure_w3_linears,
    tree_detach_to,
)
from research_propagation.probe_tcap_suffix_counterfactual import (
    QDQ_DISPLACEMENT_RATIO,
    QDQ_GRID_STEPS,
    QDQ_SAMPLE_COUNT,
    block_one_step_lr,
    first_cosine_lr,
    project_wrapped_block_qdq,
)
from research_propagation.probe_reachable_candidates import trainable_quantizer_entries
from research_propagation.reachable_candidate_acquisition import reachable_gradient_agreement


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--selected-count", type=int, default=6)
    parser.add_argument(
        "--selection-method", choices=("lcg", "pafc", "safe_cone", "single_ray"), default="lcg"
    )
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rounding-radius", type=float, default=0.10)
    parser.add_argument("--scale-radius", type=float, default=0.10)
    parser.add_argument("--update-budget", type=float, default=1.0)
    parser.add_argument("--uncertainty-scale", type=float, default=1.0)
    parser.add_argument(
        "--source-shard-gpus",
        type=int,
        default=1,
        help="number of visible GPUs used to shard the floating source; in sharded mode the next GPU hosts the anchor",
    )
    parser.add_argument(
        "--source-shard-memory-gib",
        type=int,
        default=24,
        help="per-GPU Accelerate memory cap for sharded source loading",
    )
    parser.add_argument(
        "--anchor-shard-gpus",
        type=int,
        default=1,
        help="number of consecutive visible GPUs used for the quantized anchor",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _segments(tokenizer, text: str, count: int, seqlen: int) -> tuple[list[torch.Tensor], list[str]]:
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    outputs: list[torch.Tensor] = []
    hashes: list[str] = []
    for index in range(count):
        segment = ids[:, index * seqlen : (index + 1) * seqlen].contiguous()
        if segment.shape[1] != seqlen:
            raise ValueError(f"not enough calibration tokens for segment {index}")
        outputs.append(segment)
        hashes.append(hashlib.sha256(segment.numpy().tobytes()).hexdigest())
    return outputs, hashes


def _pile_text(dataset) -> str:
    rows = dataset[:256]
    if not isinstance(rows, dict) or "text" not in rows:
        raise ValueError("Pile-10k dataset is expected to contain a text column")
    return "\n\n".join(str(text) for text in rows["text"])


@torch.no_grad()
def _project_single_ray_parameter_delta(
    block: torch.nn.Module,
    entries: list[tuple[str, str, torch.Tensor]],
    reconstruction_rows: list[tuple[torch.Tensor | None, ...]],
    *,
    lr: float,
) -> tuple[tuple[torch.Tensor | None, ...], list[dict]]:
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("single-ray learning rate must be positive and finite")
    if len(reconstruction_rows) != 4:
        raise ValueError("single-ray protocol requires exactly four source reconstruction folds")
    if any(len(row) != len(entries) for row in reconstruction_rows):
        raise ValueError("reconstruction gradient rows and quantizer entries differ")

    before = tuple(parameter.detach().clone() for _name, _group, parameter in entries)
    try:
        for parameter_index, (_name, _group, parameter) in enumerate(entries):
            gradients = []
            for row in reconstruction_rows:
                gradient = row[parameter_index]
                if gradient is None:
                    gradients.append(torch.zeros_like(parameter, dtype=torch.float32))
                    continue
                gradients.append(gradient.detach().float())
            for gradient in gradients:
                if gradient.shape != parameter.shape:
                    raise ValueError("reconstruction gradient and quantizer parameter shape mismatch")
                if not torch.isfinite(gradient).all():
                    raise ValueError("non-finite reconstruction gradient")
            mean_gradient = torch.stack(gradients).mean(dim=0).to(device=parameter.device)
            parameter.add_(torch.sign(mean_gradient).to(dtype=parameter.dtype), alpha=-lr)
        qdq = project_wrapped_block_qdq(
            block,
            ratio=QDQ_DISPLACEMENT_RATIO,
            sample_count=QDQ_SAMPLE_COUNT,
            grid_steps=QDQ_GRID_STEPS,
        )
        deltas = tuple(
            (parameter.detach() - original).detach().clone()
            for original, (_name, _group, parameter) in zip(before, entries, strict=True)
        )
        for delta, (_name, _group, parameter) in zip(deltas, entries, strict=True):
            if delta.shape != parameter.shape:
                raise ValueError("projected delta and quantizer parameter shape mismatch")
            if not torch.isfinite(delta).all():
                raise ValueError("non-finite projected single-ray delta")
        return deltas, qdq
    finally:
        for original, (_name, _group, parameter) in zip(before, entries, strict=True):
            parameter.copy_(original)


def _score_one_block(
    source_block: torch.nn.Module,
    source_rows: list[dict],
    anchor_rows: list[dict],
    *,
    block_index: int,
    depth: int,
    device: torch.device,
    bits: int,
    group_size: int,
    rounding_radius: float,
    scale_radius: float,
    update_budget: float,
    uncertainty_scale: float,
    selection_method: str,
) -> dict:
    from auto_round.alg_ext import wrapper_block_v2

    block = deepcopy(source_block)
    # A source model loaded with ``device_map=auto`` carries Accelerate hooks
    # that move inputs back to the original shard.  The probe copies one block
    # to the anchor device for its per-block VJPs, so remove those copied hooks
    # before moving the complete block; otherwise activations can be sent to a
    # different device from the copied parameters.
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(block, recurse=True)
    block = block.to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)

    source_args_rows = [tree_detach_to(row["args"], device) for row in source_rows]
    source_kwargs_rows = [tree_detach_to(row["kwargs"], device) for row in source_rows]
    source_targets = [tree_detach_to(row["source_output"], device).float() for row in source_rows]
    anchor_args_rows = [tree_detach_to(row["args"], device) for row in anchor_rows]
    anchor_kwargs_rows = [tree_detach_to(row["kwargs"], device) for row in anchor_rows]
    anchor_outputs = [tree_detach_to(row["anchor_output"], device).float() for row in anchor_rows]
    cotangents = [tree_detach_to(row["gradient"], device).float() for row in anchor_rows]

    with torch.no_grad():
        deployment_targets = [
            hidden(block(*args, **kwargs)).detach().float()
            for args, kwargs in zip(anchor_args_rows, anchor_kwargs_rows)
        ]
    linear_count = configure_w3_linears(block, bits=bits, group_size=group_size)
    wrapper_block_v2(
        block,
        enable_minmax_tuning=True,
        enable_norm_bias_tuning=False,
        enable_torch_compile=False,
        device=device,
    )
    entries = trainable_quantizer_entries(block)
    if not entries:
        raise RuntimeError("AutoRound wrapper exposed no trainable quantizer variables")
    parameters = tuple(entry[2] for entry in entries)
    radii = [scale_radius if group == "scale" else rounding_radius for _, group, _ in entries]

    reconstruction_rows: list[tuple[torch.Tensor | None, ...]] = []
    consumer_rows: list[tuple[torch.Tensor | None, ...]] = []
    agreement_rows: list[dict] = []
    reconstruction_losses: list[float] = []
    local_errors: list[float] = []
    base_task_deltas: list[float] = []
    repair_bounds: list[float] = []
    for (
        source_args,
        source_kwargs,
        source_target,
        anchor_args,
        anchor_kwargs,
        anchor_output,
        cotangent,
        deployment_target,
    ) in zip(
        source_args_rows,
        source_kwargs_rows,
        source_targets,
        anchor_args_rows,
        anchor_kwargs_rows,
        anchor_outputs,
        cotangents,
        deployment_targets,
    ):
        quantized_source = hidden(block(*source_args, **source_kwargs)).float()
        if quantized_source.shape != source_target.shape:
            raise ValueError("quantized source output and reconstruction target shapes differ")
        reconstruction = F.smooth_l1_loss(quantized_source, source_target, beta=1.0, reduction="mean")
        local_errors.append(float((quantized_source.detach() - source_target).square().mean()))
        reconstruction_losses.append(float(reconstruction.detach()))
        reconstruction_gradients = torch.autograd.grad(
            reconstruction,
            parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        del quantized_source, reconstruction

        quantized_deployment = hidden(block(*anchor_args, **anchor_kwargs)).float()
        if quantized_deployment.shape != anchor_output.shape or cotangent.shape != anchor_output.shape:
            raise ValueError("deployment output, anchor output, and cotangent shapes differ")
        base_task_deltas.append(
            float(((quantized_deployment.detach() - anchor_output) * cotangent).sum())
        )
        consumer = (quantized_deployment * cotangent).sum()
        consumer_gradients = torch.autograd.grad(
            consumer,
            parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        del quantized_deployment, consumer

        reconstruction_gradients = tuple(
            None if gradient is None else gradient.detach() for gradient in reconstruction_gradients
        )
        consumer_gradients = tuple(None if gradient is None else gradient.detach() for gradient in consumer_gradients)
        reconstruction_rows.append(reconstruction_gradients)
        consumer_rows.append(consumer_gradients)
        agreement_rows.append(
            reachable_gradient_agreement(consumer_gradients, reconstruction_gradients, radii).__dict__
        )

        repair_squared_norm = float((deployment_target - anchor_output).square().sum())
        gradient_squared_norm = float(cotangent.square().sum())
        repair_bounds.append(math.sqrt(max(repair_squared_norm * gradient_squared_norm, 0.0)))
        agreement_rows[-1].update(
            {
                "repair_squared_norm": repair_squared_norm,
                "gradient_squared_norm": gradient_squared_norm,
                "repair_upper_bound": repair_bounds[-1],
            }
        )

    single_ray = None
    single_ray_qdq: list[dict] = []
    single_ray_lr = None
    single_ray_delta_norm = None
    if selection_method == "single_ray":
        first_middle_lr = first_cosine_lr()
        first_last_lr = first_cosine_lr(peak_lr=0.01)
        single_ray_lr = block_one_step_lr(
            block_index,
            depth=depth,
            middle_lr=first_middle_lr,
            last_lr=first_last_lr,
        )
        projected_deltas, single_ray_qdq = _project_single_ray_parameter_delta(
            block,
            entries,
            reconstruction_rows,
            lr=single_ray_lr,
        )
        single_ray_delta_norm = math.sqrt(
            sum(
                0.0 if delta is None else float(delta.detach().float().square().sum().cpu())
                for delta in projected_deltas
            )
        )
        single_ray = single_ray_descent_score(
            consumer_rows,
            projected_deltas,
            base_task_deltas,
            uncertainty_scale=uncertainty_scale,
        )

    cone = reachable_descent_cone_score(
        consumer_rows,
        reconstruction_rows,
        radii,
        uncertainty_scale=uncertainty_scale,
        update_budget=update_budget,
    )
    pafc = None
    if selection_method == "pafc":
        pafc = parent_acceptance_feasibility(
            consumer_rows,
            base_task_deltas,
            radii,
            [parameter.numel() for parameter in parameters],
            margin=0.0,
            trust_radius=1.0,
        )
    safe_cone = None
    if selection_method == "safe_cone":
        safe_cone = safe_reachable_descent_cone_score(
            consumer_rows,
            reconstruction_rows,
            radii,
            base_task_deltas,
            margin=0.0,
            uncertainty_scale=uncertainty_scale,
            update_budget=update_budget,
        )
    mean_repair = sum(repair_bounds) / len(repair_bounds)
    mean_local_error = sum(local_errors) / len(local_errors)
    mean_reconstruction_loss = sum(reconstruction_losses) / len(reconstruction_losses)
    values = [float(row["aligned_descent"]) for row in agreement_rows]
    mean_v37 = sum(values) / len(values)
    if len(values) > 1:
        variance = sum((value - mean_v37) ** 2 for value in values) / (len(values) - 1)
        v37_se = math.sqrt(variance / len(values))
    else:
        v37_se = 0.0

    del block, source_args_rows, source_kwargs_rows, source_targets
    del anchor_args_rows, anchor_kwargs_rows, anchor_outputs, cotangents, deployment_targets
    del reconstruction_rows, consumer_rows
    return {
        "lcg_acquisition_score": cone.score,
        "lcg_mean_gain": cone.mean_gain,
        "lcg_standard_error": cone.standard_error,
        "lcg_selected_direction_weights": list(cone.selected_direction_weights),
        "lcg_segment_gains": list(cone.segment_gains),
        "lcg_cone_rank": cone.cone_rank,
        "lcg_cone_condition_number": cone.cone_condition_number,
        "lcg_solver_success": cone.solver_success,
        "pafc_linearly_feasible": None if pafc is None else pafc.linearly_feasible,
        "pafc_feasible_at_unit_trust": None if pafc is None else pafc.feasible_at_trust_radius,
        "pafc_minimum_normalized_rms": None if pafc is None else pafc.minimum_normalized_rms,
        "pafc_solver_success": None if pafc is None else pafc.solver_success,
        "pafc_active_constraint_count": None if pafc is None else pafc.active_constraint_count,
        "pafc_constraint_slack": [] if pafc is None else list(pafc.normalized_constraint_slack),
        "safe_cone_feasible": None if safe_cone is None else safe_cone.feasible,
        "safe_cone_solver_success": None if safe_cone is None else safe_cone.solver_success,
        "safe_cone_solver_status": None if safe_cone is None else safe_cone.solver_status,
        "safe_cone_score": None if safe_cone is None else safe_cone.score,
        "safe_cone_mean_gain": None if safe_cone is None else safe_cone.mean_gain,
        "safe_cone_standard_error": None if safe_cone is None else safe_cone.standard_error,
        "safe_cone_weights": [] if safe_cone is None else list(safe_cone.weights),
        "safe_cone_segment_gains": [] if safe_cone is None else list(safe_cone.segment_gains),
        "safe_cone_segment_direction_gains": (
            [] if safe_cone is None else [list(row) for row in safe_cone.segment_direction_gains]
        ),
        "safe_cone_base_task_deltas": [] if safe_cone is None else list(base_task_deltas),
        "safe_cone_constraint_residuals": (
            [] if safe_cone is None else list(safe_cone.constraint_residuals)
        ),
        "single_ray_score": None if single_ray is None else single_ray.score,
        "single_ray_mean_gain": None if single_ray is None else single_ray.mean_gain,
        "single_ray_standard_error": None if single_ray is None else single_ray.standard_error,
        "single_ray_segment_gains": [] if single_ray is None else list(single_ray.segment_gains),
        "single_ray_direction_mass": None if single_ray is None else single_ray.selected_direction_weights[0],
        "single_ray_first_lr": single_ray_lr,
        "single_ray_delta_l2_norm": single_ray_delta_norm,
        "single_ray_qdq_projected_modules": [] if single_ray is None else single_ray_qdq,
        "single_ray_tangent_type": (
            None
            if single_ray is None
            else "projected_qdq_delta_after_direct_sign_mean_reconstruction_gradient_step"
        ),
        "single_ray_base_task_deltas": [] if single_ray is None else list(base_task_deltas),
        "repair_upper_bound_mean": mean_repair,
        "local_error_mse": mean_local_error,
        "reconstruction_loss_mean": mean_reconstruction_loss,
        "v37_acquisition_score": mean_v37 + v37_se,
        "v37_mean": mean_v37,
        "v37_standard_error": v37_se,
        "aligned_descent_mean": mean_v37,
        "probe_count": len(agreement_rows),
        "consumer_norm_mean": sum(row["consumer_norm"] for row in agreement_rows) / len(agreement_rows),
        "reconstruction_norm_mean": sum(row["reconstruction_norm"] for row in agreement_rows) / len(agreement_rows),
        "cosine_mean": sum(row["cosine"] for row in agreement_rows) / len(agreement_rows),
        "conflict_rate": sum(bool(row["conflict"]) for row in agreement_rows) / len(agreement_rows),
        # Keep a compact fold-level train-only view so downstream selectors do not
        # have to reconstruct uncertainty from a mean-only summary.  This does not
        # include activations, gradients, checkpoints, or any held-out data.
        "rc2a_folds": [
            {
                "fold": fold,
                "aligned_descent": float(row["aligned_descent"]),
                "reconstruction_norm": float(row["reconstruction_norm"]),
                "cosine": float(row["cosine"]),
                "gradient_squared_norm": float(row["gradient_squared_norm"]),
            }
            for fold, row in enumerate(agreement_rows)
        ],
        "linear_count": linear_count,
        "parameter_numel": sum(parameter.numel() for parameter in parameters),
        "rounding_parameter_numel": sum(parameter.numel() for (_, group, parameter) in entries if group == "rounding"),
        "scale_parameter_numel": sum(parameter.numel() for (_, group, parameter) in entries if group == "scale"),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if args.source_shard_gpus <= 0:
        raise ValueError("source-shard-gpus must be positive")
    if args.source_shard_memory_gib <= 0:
        raise ValueError("source-shard-memory-gib must be positive")
    if args.anchor_shard_gpus <= 0:
        raise ValueError("anchor-shard-gpus must be positive")
    colocated_single_gpu = False
    if args.source_shard_gpus == 1 and args.anchor_shard_gpus == 1:
        visible_gpus = [item.strip() for item in visible.split(",") if item.strip()]
        if torch.cuda.device_count() == 1 and len(visible_gpus) == 1:
            # Legacy mode: source and anchor share one physical GPU.
            colocated_single_gpu = True
            anchor_device_index = 0
        elif torch.cuda.device_count() == 2 and len(visible_gpus) == 2:
            # Capacity-limited mode: keep the BF16 source and quantized anchor
            # on separate cards without sharding either model.
            anchor_device_index = 1
        else:
            raise ValueError(
                "one source plus one anchor GPU requires exactly one co-located GPU "
                "or two separate visible GPUs"
            )
    else:
        required_gpus = args.source_shard_gpus + args.anchor_shard_gpus
        if torch.cuda.device_count() < required_gpus or not visible:
            raise ValueError("sharded mode requires source-shard-gpus plus anchor-shard-gpus visible GPUs")
        anchor_device_index = args.source_shard_gpus
    if args.segments < 2 or args.seqlen <= 0 or args.selected_count <= 0:
        raise ValueError("invalid segment, sequence-length, or selection budget")
    if not 0.0 < args.update_budget <= 1.0 or args.uncertainty_scale < 0:
        raise ValueError("invalid one-step update budget or uncertainty scale")

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    output = args.output.resolve()
    output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    device = torch.device(f"cuda:{anchor_device_index}")
    started = time.perf_counter()
    timing: dict[str, float] = {}

    stage = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    wiki = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    wiki_segments, wiki_hashes = _segments(tokenizer, "\n\n".join(wiki["text"]), args.segments, args.seqlen)
    pile = load_dataset("NeelNanda/pile-10k", split="train")
    pile_segments, pile_hashes = _segments(tokenizer, _pile_text(pile), args.segments, args.seqlen)
    timing["dataset_and_tokenization_seconds"] = time.perf_counter() - stage

    stage = time.perf_counter()
    source_load_kwargs = {}
    if not colocated_single_gpu:
        # Keep the BF16 source on the first N GPUs and reserve the following
        # visible devices for the quantized anchor and its exact VJP graph.
        source_load_kwargs = {
            "device_map": "auto",
            "max_memory": {
                **{index: f"{args.source_shard_memory_gib}GiB" for index in range(args.source_shard_gpus)},
                "cpu": "128GiB",
            },
        }
    reference = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
        **source_load_kwargs,
    ).eval()
    anchor_device_map = None
    if args.anchor_shard_gpus > 1:
        anchor_config = json.loads((Path(args.anchor) / "config.json").read_text())
        anchor_depth = int(anchor_config["num_hidden_layers"])
        anchor_devices = list(
            range(anchor_device_index, anchor_device_index + args.anchor_shard_gpus)
        )
        anchor_device_map = {
            "model.embed_tokens": anchor_devices[0],
            "model.rotary_emb": anchor_devices[0],
            "model.norm": anchor_devices[-1],
            "lm_head": anchor_devices[-1],
        }
        for block_index in range(anchor_depth):
            device_offset = min(
                args.anchor_shard_gpus - 1,
                block_index * args.anchor_shard_gpus // anchor_depth,
            )
            anchor_device_map[f"model.layers.{block_index}"] = anchor_devices[device_offset]
    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
        device_map=anchor_device_map,
    )
    if len(anchor.model.layers) != len(reference.model.layers):
        raise ValueError("source and anchor decoder depths differ")
    depth = len(anchor.model.layers)
    if args.selected_count > depth:
        raise ValueError("selection budget exceeds decoder depth")
    timing["model_load_seconds"] = time.perf_counter() - stage

    for gpu_index in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(gpu_index)
    source_contexts: list[dict[int, dict]] = []
    stage = time.perf_counter()
    if colocated_single_gpu:
        reference.to(device)
    source_input_device = next(reference.get_input_embeddings().parameters()).device
    for segment in pile_segments:
        source_contexts.append(capture_source_contexts(reference, segment.to(source_input_device)))
    if colocated_single_gpu:
        reference.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    timing["source_context_seconds"] = time.perf_counter() - stage

    anchor_contexts: list[dict[int, dict]] = []
    anchor_nll: list[float] = []
    stage = time.perf_counter()
    for segment in wiki_segments:
        nll, records = capture_anchor_cotangents(anchor, segment.to(device))
        anchor_nll.append(nll)
        anchor_contexts.append(records)
        gc.collect()
        torch.cuda.empty_cache()
    timing["anchor_cotangent_seconds"] = time.perf_counter() - stage

    summaries: list[dict] = []
    block_seconds: dict[str, float] = {}
    stage = time.perf_counter()
    for block_index in range(depth):
        block_started = time.perf_counter()
        result = _score_one_block(
            reference.model.layers[block_index],
            [rows[block_index] for rows in source_contexts],
            [rows[block_index] for rows in anchor_contexts],
            block_index=block_index,
            depth=depth,
            device=device,
            bits=args.bits,
            group_size=args.group_size,
            rounding_radius=args.rounding_radius,
            scale_radius=args.scale_radius,
            update_budget=args.update_budget,
            uncertainty_scale=args.uncertainty_scale,
            selection_method=args.selection_method,
        )
        summaries.append({"block": block_index, **result})
        block_seconds[str(block_index)] = time.perf_counter() - block_started
        gc.collect()
        torch.cuda.empty_cache()
    timing["block_vjp_and_cone_solve_seconds"] = time.perf_counter() - stage
    elapsed = time.perf_counter() - started

    if args.selection_method == "pafc":
        selection_pool = [row for row in summaries if row["pafc_feasible_at_unit_trust"]]
        ranked_rows = sorted(
            selection_pool,
            key=lambda row: (float(row["pafc_minimum_normalized_rms"]), int(row["block"])),
        )
    elif args.selection_method == "safe_cone":
        selection_pool = [
            row
            for row in summaries
            if bool(row["safe_cone_feasible"])
            and float(row["safe_cone_score"]) > 0.0
        ]
        ranked_rows = sorted(
            selection_pool,
            key=lambda row: (-float(row["safe_cone_score"]), int(row["block"])),
        )
    elif args.selection_method == "single_ray":
        ranked_rows = sorted(
            summaries,
            key=lambda row: (-float(row["single_ray_score"]), int(row["block"])),
        )
    else:
        ranked_rows = sorted(
            summaries,
            key=lambda row: (-float(row["lcg_acquisition_score"]), int(row["block"])),
        )
    selected = sorted(row["block"] for row in ranked_rows[: args.selected_count])
    result = {
        "method": {
            "pafc": "RAUBA-parent-acceptance-feasibility-certificate-v1",
            "lcg": "RAUBA-LOQ-reachable-sign-cone-one-SE-v1",
            "safe_cone": "RAUBA-safe-reachable-parent-acquisition-v1",
            "single_ray": "RAUBA-projected-single-ray-task-acquisition-v1",
        }[args.selection_method],
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "dataset": "NeelNanda/pile-10k:train reconstruction + wikitext-2-raw-v1:train task",
        "candidate_input": "NeelNanda/pile-10k:train (gradient-only calibration; no parent optimization)",
        "validation_or_test_input": None,
        "source_context_input_hashes": pile_hashes,
        "task_context_input_hashes": wiki_hashes,
        "anchor_segment_nll": anchor_nll,
        "configuration": {
            "segments": args.segments,
            "seqlen": args.seqlen,
            "selected_count": args.selected_count,
            "selection_method": args.selection_method,
            "source_shard_gpus": args.source_shard_gpus,
            "anchor_shard_gpus": args.anchor_shard_gpus,
            "anchor_logical_gpu": anchor_device_index,
            "bits": args.bits,
            "group_size": args.group_size,
            "weight_only": True,
            "reconstruction_dataset": "NeelNanda/pile-10k:train",
            "task_dataset": "wikitext-2-raw-v1:train",
            "rounding_radius": args.rounding_radius,
            "scale_radius": args.scale_radius,
            "one_step_update_mass_budget": args.update_budget,
            "one_standard_error_scale": args.uncertainty_scale,
            "safe_linearized_margin": 0.0 if args.selection_method == "safe_cone" else None,
            "single_ray_tangent_type": (
                "projected_qdq_delta_after_direct_sign_mean_reconstruction_gradient_step"
                if args.selection_method == "single_ray"
                else None
            ),
            "single_ray_first_middle_lr": first_cosine_lr() if args.selection_method == "single_ray" else None,
            "single_ray_first_last_lr": (
                first_cosine_lr(peak_lr=0.01) if args.selection_method == "single_ray" else None
            ),
            "single_ray_qdq_displacement_ratio": (
                QDQ_DISPLACEMENT_RATIO if args.selection_method == "single_ray" else None
            ),
            "parent_training_steps_executed": 0,
        },
        "selection_rule": {
            "pafc": "filter to blocks whose minimum normalized RMS quantizer displacement is at most one and whose linearized anchor-NLL constraints are jointly feasible; select up to K by ascending minimum normalized RMS, then block index",
            "lcg": "top-K by nonnegative mean-minus-one-SE task gain optimized over the convex hull of no-op and per-segment SignSGD reconstruction steps; deterministic block-index tie-break",
            "safe_cone": "filter to blocks with a feasible convex mixture of actual per-segment SignSGD reconstruction directions satisfying every training-fold linearized anchor-NLL nonincrease constraint and with positive mean-minus-one-SE gain; select up to K by decreasing robust gain, then block index; no refill",
            "single_ray": "top-K by candidate-free mean-minus-one-SE predicted anchor-relative gain from Δφ produced by one direct mean-reconstruction SignSGD step at TCAP first LR followed by the existing QDQ displacement projection, including current base task deltas; deterministic block-index tie-break",
        }[args.selection_method],
        "selected_blocks": selected,
        "summary": summaries,
        "audit": {
            "optimizer_updates_executed": 0,
            "transient_sign_step_and_qdq_projection_evaluations": (
                depth if args.selection_method == "single_ray" else 0
            ),
            "updated_candidate_block_forwards": 0,
            "packed_candidate_weights_written": 0,
            "model_checkpoint_written": False,
            "quantizer_vjp_passes": depth * args.segments * 2,
            "full_anchor_nll_cotangents": depth * args.segments,
            "source_prefix_reconstruction_gradients": depth * args.segments,
            "training_segments_only": True,
            "validation_or_test_read": False,
        },
        "cost": {
            "elapsed_seconds": elapsed,
            "stage_seconds": timing,
            "per_block_seconds": block_seconds,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_cuda_allocated_bytes_by_visible_gpu": {
                str(index): torch.cuda.max_memory_allocated(index)
                for index in range(torch.cuda.device_count())
            },
            "peak_cuda_reserved_bytes_by_visible_gpu": {
                str(index): torch.cuda.max_memory_reserved(index)
                for index in range(torch.cuda.device_count())
            },
            "physical_gpu": visible,
        },
        "source_sha256": {
            name: hashlib.sha256((root / "code/research_propagation" / name).read_bytes()).hexdigest()
            for name in (
                "lcg_acquisition.py",
                "pafc_acquisition.py",
                "safe_reachable_cone.py",
                "probe_lcg_reachable_descent_cone.py",
                "probe_exact_reachable_candidates.py",
                "reachable_candidate_acquisition.py",
            )
        },
        "frozen_at_unix": time.time(),
    }
    (output / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"selected_blocks": selected, "cost": result["cost"]}, indent=2))


if __name__ == "__main__":
    main()
