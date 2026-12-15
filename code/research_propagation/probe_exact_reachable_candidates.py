#!/usr/bin/env python3
"""Exact-downstream QRCA probe using anchor NLL gradients and W3 STE VJPs.

Unlike the logit-lens pilot, the consumer cotangent is back-propagated through
the complete quantized anchor.  Each floating-point source block is copied,
wrapped with AutoRound's real W3 rounding/scale variables, and evaluated on the
corresponding anchor input.  The V2/V3/RAUBA paths never update those variables;
the rejected V4 path may take explicitly audited disposable steps.  No path
writes a model checkpoint.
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
from typing import Any

import torch
import torch.nn.functional as F

from research_propagation.pre_generation_diagnostic import hidden, mean_repair_upper_bounds
from research_propagation.probe_reachable_candidates import (
    matched_riub_blocks,
    trainable_quantizer_entries,
)
from research_propagation.reachable_candidate_acquisition import (
    aggregate_probe_rows,
    reachable_gradient_agreement,
    select_reachable_blocks,
)


def tree_detach_to(value: Any, device: str | torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(tree_detach_to(item, device) for item in value)
    if isinstance(value, list):
        return [tree_detach_to(item, device) for item in value]
    if isinstance(value, dict):
        return {key: tree_detach_to(item, device) for key, item in value.items()}
    return value


def configure_w3_linears(block: torch.nn.Module, *, bits: int, group_size: int) -> int:
    count = 0
    for module in block.modules():
        if type(module) is not torch.nn.Linear:
            continue
        module.bits = bits
        module.group_size = group_size
        module.sym = True
        module.data_type = "int"
        module.scale_dtype = torch.float16
        module.act_bits = 16
        module.act_group_size = group_size
        module.act_sym = True
        module.act_data_type = "float"
        module.act_dynamic = True
        count += 1
    if count == 0:
        raise ValueError("decoder block has no supported linear layers")
    return count


def capture_anchor_cotangents(anchor, input_ids: torch.Tensor) -> tuple[float, dict[int, dict]]:
    """Capture each block input and exact full-anchor NLL output cotangent."""

    records: dict[int, dict] = {}
    handles = []
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)

    def hook_for(index: int):
        def hook(_module, args, kwargs, output):
            h = hidden(output)
            if not h.requires_grad:
                h.requires_grad_(True)
            records[index] = {
                "args": tree_detach_to(args, "cpu"),
                "kwargs": tree_detach_to(kwargs, "cpu"),
                "anchor_output": h.detach().to("cpu"),
            }

            def save_gradient(gradient):
                records[index]["gradient"] = gradient.detach().to("cpu")
                return gradient

            h.register_hook(save_gradient)

        return hook

    try:
        for index, layer in enumerate(anchor.model.layers):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        logits = anchor(input_ids=input_ids, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            input_ids[:, 1:].reshape(-1),
        )
        loss.backward()
        if len(records) != len(anchor.model.layers) or any(
            "gradient" not in record for record in records.values()
        ):
            raise RuntimeError("incomplete exact-downstream cotangent capture")
        return float(loss.detach()), records
    finally:
        for handle in handles:
            handle.remove()


def capture_source_contexts(source, input_ids: torch.Tensor) -> dict[int, dict]:
    """Capture the floating-prefix inputs that sparse candidate training sees."""

    records: dict[int, dict] = {}
    handles = []
    source.eval()

    def hook_for(index: int):
        def hook(_module, args, kwargs, output):
            records[index] = {
                "args": tree_detach_to(args, "cpu"),
                "kwargs": tree_detach_to(kwargs, "cpu"),
                "source_output": hidden(output).detach().to("cpu"),
            }

        return hook

    try:
        for index, layer in enumerate(source.model.layers):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        with torch.inference_mode():
            source(input_ids=input_ids, use_cache=False)
        if len(records) != len(source.model.layers):
            raise RuntimeError("incomplete floating-source context capture")
        return records
    finally:
        for handle in handles:
            handle.remove()


def score_source_block(
    source_block: torch.nn.Module,
    record: dict,
    *,
    device: torch.device,
    bits: int,
    group_size: int,
    rounding_radius: float,
    scale_radius: float,
) -> dict:
    """Measure true downstream/reconstruction VJP agreement without an update."""

    from auto_round.alg_ext import wrapper_block_v2

    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    args = tree_detach_to(record["args"], device)
    kwargs = tree_detach_to(record["kwargs"], device)
    cotangent = tree_detach_to(record["gradient"], device).float()
    anchor_output = tree_detach_to(record["anchor_output"], device).float()
    with torch.no_grad():
        target = hidden(block(*args, **kwargs)).detach().float()
    repair_squared_norm = float((target - anchor_output).square().sum())
    gradient_squared_norm = float(cotangent.square().sum())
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
    quantized = hidden(block(*args, **kwargs)).float()
    if quantized.shape != target.shape or cotangent.shape != target.shape:
        raise ValueError("source output, target, and anchor cotangent shapes differ")
    reconstruction = F.smooth_l1_loss(quantized, target, beta=1.0, reduction="mean")
    consumer_linearization = (quantized * cotangent).sum()
    reconstruction_gradients = torch.autograd.grad(
        reconstruction,
        parameters,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    consumer_gradients = torch.autograd.grad(
        consumer_linearization,
        parameters,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    radii = [
        scale_radius if group == "scale" else rounding_radius
        for _, group, _ in entries
    ]
    agreement = reachable_gradient_agreement(
        consumer_gradients, reconstruction_gradients, radii
    )
    output = {
        **agreement.__dict__,
        "reconstruction_loss": float(reconstruction.detach()),
        "consumer_linearization": float(consumer_linearization.detach()),
        "repair_upper_bound": math.sqrt(repair_squared_norm * gradient_squared_norm),
        "repair_squared_norm": repair_squared_norm,
        "gradient_squared_norm": gradient_squared_norm,
        "linear_count": linear_count,
        "rounding_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "rounding"
        ),
        "scale_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "scale"
        ),
    }
    del block, args, kwargs, quantized, target, cotangent, anchor_output
    return output


def score_transported_source_block(
    source_block: torch.nn.Module,
    anchor_record: dict,
    source_record: dict,
    *,
    device: torch.device,
    bits: int,
    group_size: int,
    rounding_radius: float,
    scale_radius: float,
) -> dict:
    """Transport the real source-training step into the deployment cotangent.

    Candidate AutoRound optimizes reconstruction on floating-source prefix
    activations, whereas the candidate is ultimately composed into the W3
    anchor.  This score therefore pairs the reconstruction gradient measured
    in the *training* context with the task cotangent measured in the
    *deployment* context.  Both gradients act on the same copied quantizer
    variables, so their inner product predicts the first candidate-training
    step's deployed task effect without generating the candidate.
    """

    from auto_round.alg_ext import wrapper_block_v2

    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    anchor_args = tree_detach_to(anchor_record["args"], device)
    anchor_kwargs = tree_detach_to(anchor_record["kwargs"], device)
    source_args = tree_detach_to(source_record["args"], device)
    source_kwargs = tree_detach_to(source_record["kwargs"], device)
    cotangent = tree_detach_to(anchor_record["gradient"], device).float()
    anchor_output = tree_detach_to(anchor_record["anchor_output"], device).float()
    source_target = tree_detach_to(source_record["source_output"], device).float()
    with torch.no_grad():
        anchor_target = hidden(block(*anchor_args, **anchor_kwargs)).detach().float()
    repair_squared_norm = float((anchor_target - anchor_output).square().sum())
    gradient_squared_norm = float(cotangent.square().sum())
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
    quantized_anchor = hidden(block(*anchor_args, **anchor_kwargs)).float()
    quantized_source = hidden(block(*source_args, **source_kwargs)).float()
    if (
        quantized_anchor.shape != anchor_target.shape
        or quantized_source.shape != source_target.shape
        or cotangent.shape != quantized_anchor.shape
    ):
        raise ValueError("training/deployment probe tensor shapes differ")
    training_reconstruction = F.smooth_l1_loss(
        quantized_source, source_target, beta=1.0, reduction="mean"
    )
    deployment_reconstruction = F.smooth_l1_loss(
        quantized_anchor, anchor_target, beta=1.0, reduction="mean"
    )
    consumer_linearization = (quantized_anchor * cotangent).sum()
    deployment_reconstruction_gradients = torch.autograd.grad(
        deployment_reconstruction,
        parameters,
        retain_graph=True,
        create_graph=False,
        allow_unused=True,
    )
    consumer_gradients = torch.autograd.grad(
        consumer_linearization,
        parameters,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    training_reconstruction_gradients = torch.autograd.grad(
        training_reconstruction,
        parameters,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )
    radii = [
        scale_radius if group == "scale" else rounding_radius
        for _, group, _ in entries
    ]
    agreement = reachable_gradient_agreement(
        consumer_gradients, training_reconstruction_gradients, radii
    )
    transport = reachable_gradient_agreement(
        deployment_reconstruction_gradients,
        training_reconstruction_gradients,
        radii,
    )
    output = {
        **agreement.__dict__,
        "reconstruction_loss": float(training_reconstruction.detach()),
        "training_reconstruction_loss": float(training_reconstruction.detach()),
        "deployment_reconstruction_loss": float(deployment_reconstruction.detach()),
        "consumer_linearization": float(consumer_linearization.detach()),
        "transport_cosine": transport.cosine,
        "transport_conflict": transport.conflict,
        "repair_upper_bound": math.sqrt(repair_squared_norm * gradient_squared_norm),
        "repair_squared_norm": repair_squared_norm,
        "gradient_squared_norm": gradient_squared_norm,
        "linear_count": linear_count,
        "rounding_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "rounding"
        ),
        "scale_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "scale"
        ),
    }
    del (
        block,
        anchor_args,
        anchor_kwargs,
        source_args,
        source_kwargs,
        quantized_anchor,
        quantized_source,
        anchor_target,
        source_target,
        cotangent,
        anchor_output,
    )
    return output


def score_truncated_source_block(
    source_block: torch.nn.Module,
    record: dict,
    *,
    device: torch.device,
    bits: int,
    group_size: int,
    probe_steps: int,
    probe_lr: float,
    rounding_radius: float,
    scale_radius: float,
) -> dict:
    """Run a few disposable SignSGD steps and measure the reachable NLL response."""

    if probe_steps <= 0 or probe_lr <= 0:
        raise ValueError("truncated probe steps and learning rate must be positive")
    from auto_round.alg_ext import wrapper_block_v2

    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    args = tree_detach_to(record["args"], device)
    kwargs = tree_detach_to(record["kwargs"], device)
    cotangent = tree_detach_to(record["gradient"], device).float()
    anchor_output = tree_detach_to(record["anchor_output"], device).float()
    with torch.no_grad():
        target = hidden(block(*args, **kwargs)).detach().float()
    repair_squared_norm = float((target - anchor_output).square().sum())
    gradient_squared_norm = float(cotangent.square().sum())
    linear_count = configure_w3_linears(block, bits=bits, group_size=group_size)
    wrapper_block_v2(
        block,
        enable_minmax_tuning=True,
        enable_norm_bias_tuning=False,
        enable_torch_compile=False,
        device=device,
    )
    entries = trainable_quantizer_entries(block)
    parameters = tuple(entry[2] for entry in entries)
    if not parameters:
        raise RuntimeError("AutoRound wrapper exposed no trainable quantizer variables")

    def measure():
        quantized = hidden(block(*args, **kwargs)).float()
        reconstruction = F.smooth_l1_loss(quantized, target, beta=1.0, reduction="mean")
        consumer = (quantized * cotangent).sum()
        return quantized, reconstruction, consumer

    quantized, reconstruction, consumer = measure()
    reconstruction_gradients = torch.autograd.grad(
        reconstruction, parameters, retain_graph=True, allow_unused=True
    )
    consumer_gradients = torch.autograd.grad(
        consumer, parameters, retain_graph=False, allow_unused=True
    )
    radii = [
        scale_radius if group == "scale" else rounding_radius
        for _, group, _ in entries
    ]
    agreement = reachable_gradient_agreement(
        consumer_gradients, reconstruction_gradients, radii
    )
    initial_consumer = float(consumer.detach())
    trajectory = [{
        "step": 0,
        "reconstruction_loss": float(reconstruction.detach()),
        "consumer_linearization": initial_consumer,
    }]
    del quantized, consumer, reconstruction_gradients, consumer_gradients
    # The two diagnostic VJPs above consume their graph.  Rebuild the initial
    # reconstruction graph before taking the first disposable optimizer step.
    quantized, reconstruction, consumer = measure()
    del quantized, consumer
    for step in range(1, probe_steps + 1):
        gradients = torch.autograd.grad(
            reconstruction, parameters, retain_graph=False, allow_unused=True
        )
        with torch.no_grad():
            for (_name, group, parameter), gradient in zip(entries, gradients):
                if gradient is None:
                    continue
                parameter.add_(torch.sign(gradient), alpha=-probe_lr)
                if group == "rounding":
                    parameter.clamp_(-rounding_radius, rounding_radius)
                else:
                    parameter.clamp_(1.0 - scale_radius, 1.0)
        quantized, reconstruction, consumer = measure()
        trajectory.append({
            "step": step,
            "reconstruction_loss": float(reconstruction.detach()),
            "consumer_linearization": float(consumer.detach()),
        })
        del quantized, consumer
    best = min(trajectory, key=lambda row: (row["reconstruction_loss"], row["step"]))
    improvement = max(initial_consumer - best["consumer_linearization"], 0.0)
    output = {
        **agreement.__dict__,
        "truncated_reachable_improvement": improvement,
        "best_probe_step": best["step"],
        "initial_reconstruction_loss": trajectory[0]["reconstruction_loss"],
        "best_reconstruction_loss": best["reconstruction_loss"],
        "trajectory": trajectory,
        "repair_upper_bound": math.sqrt(repair_squared_norm * gradient_squared_norm),
        "repair_squared_norm": repair_squared_norm,
        "gradient_squared_norm": gradient_squared_norm,
        "linear_count": linear_count,
        "rounding_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "rounding"
        ),
        "scale_parameter_numel": sum(
            parameter.numel() for _, group, parameter in entries if group == "scale"
        ),
    }
    del block, args, kwargs, target, cotangent, anchor_output, reconstruction
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--riub-diagnostic", type=Path)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--selected-count", type=int, default=8)
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--rounding-radius", type=float, default=0.10)
    parser.add_argument("--scale-radius", type=float, default=0.10)
    parser.add_argument("--uncertainty-scale", type=float, default=1.0)
    parser.add_argument("--score-geometry", choices=("l2", "sign"), default="l2")
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--probe-lr", type=float, default=0.02)
    parser.add_argument(
        "--transported",
        action="store_true",
        help=(
            "Pair the deployment-context task gradient with the floating-prefix "
            "reconstruction gradient used by candidate training (RAUBA-V6)."
        ),
    )
    parser.add_argument(
        "--riub-core-count",
        type=int,
        default=0,
        help="If positive, reserve this many slots for RIUB and fill remaining slots by QRCA outside the core.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise ValueError("exactly one visible physical GPU is required")
    if min(
        args.segments,
        args.seqlen,
        args.selected_count,
        args.bits,
        args.group_size,
    ) <= 0:
        raise ValueError("probe sizes must be positive")
    if min(args.rounding_radius, args.scale_radius) < 0:
        raise ValueError("trust radii must be non-negative")
    if args.transported and args.probe_steps:
        raise ValueError("transported zero-update scoring cannot use optimizer-orbit probe steps")
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    started = time.perf_counter()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    corpus = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    ids = tokenizer(
        "\n\n".join(corpus["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids
    reference = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    if len(anchor.model.layers) != len(reference.model.layers):
        raise ValueError("source and anchor decoder depths differ")
    depth = len(anchor.model.layers)
    if args.selected_count > depth:
        raise ValueError("selected count exceeds decoder depth")
    torch.cuda.reset_peak_memory_stats()
    rows: dict[int, list[dict]] = {index: [] for index in range(depth)}
    records = []
    source_contexts = None
    if args.transported:
        source_contexts = []
        reference.to(device)
        for segment_index in range(args.segments):
            segment = ids[:, segment_index * args.seqlen : (segment_index + 1) * args.seqlen]
            if segment.shape[1] != args.seqlen:
                raise ValueError("insufficient calibration text")
            source_contexts.append(capture_source_contexts(reference, segment.to(device)))
        reference.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    for segment_index in range(args.segments):
        segment = ids[:, segment_index * args.seqlen : (segment_index + 1) * args.seqlen]
        if segment.shape[1] != args.seqlen:
            raise ValueError("insufficient calibration text")
        nll, captured = capture_anchor_cotangents(anchor, segment.to(device))
        segment_rows = []
        for block_index in range(depth):
            scorer = (
                score_transported_source_block
                if args.transported
                else score_truncated_source_block
                if args.probe_steps
                else score_source_block
            )
            scorer_kwargs = dict(
                device=device,
                bits=args.bits,
                group_size=args.group_size,
                rounding_radius=args.rounding_radius,
                scale_radius=args.scale_radius,
            )
            if args.probe_steps:
                scorer_kwargs.update(probe_steps=args.probe_steps, probe_lr=args.probe_lr)
            if args.transported:
                row = scorer(
                    reference.model.layers[block_index],
                    captured[block_index],
                    source_contexts[segment_index][block_index],
                    **scorer_kwargs,
                )
            else:
                row = scorer(
                    reference.model.layers[block_index],
                    captured[block_index],
                    **scorer_kwargs,
                )
            rows[block_index].append(row)
            segment_rows.append({"block": block_index, **row})
            gc.collect()
            torch.cuda.empty_cache()
        records.append(
            {
                "segment": segment_index,
                "input_sha256": hashlib.sha256(segment.numpy().tobytes()).hexdigest(),
                "anchor_nll": nll,
                "blocks": segment_rows,
            }
        )
        del captured
        gc.collect()
        torch.cuda.empty_cache()
    score_key = (
        "truncated_reachable_improvement"
        if args.probe_steps
        else "sign_aligned_descent"
        if args.score_geometry == "sign"
        else "aligned_descent"
    )
    summary = [
        {
            "block": block,
            **aggregate_probe_rows(
                rows[block],
                uncertainty_scale=args.uncertainty_scale,
                score_key=score_key,
            ),
            "repair_upper_bound_mean": sum(
                row["repair_upper_bound"] for row in rows[block]
            )
            / len(rows[block]),
        }
        for block in range(depth)
    ]
    reachable_only = select_reachable_blocks(summary, args.selected_count)
    self_riub_control = sorted(
        row["block"]
        for row in sorted(
            summary,
            key=lambda row: (-row["repair_upper_bound_mean"], row["block"]),
        )[: args.selected_count]
    )
    if args.riub_core_count:
        if not 0 < args.riub_core_count < args.selected_count:
            raise ValueError("RIUB core count must be between zero and selected count")
        core = sorted(
            row["block"]
            for row in sorted(
                summary,
                key=lambda row: (-row["repair_upper_bound_mean"], row["block"]),
            )[: args.riub_core_count]
        )
        exceptions = []
        for row in sorted(
            summary, key=lambda row: (-row["acquisition_score"], row["block"])
        ):
            if row["block"] not in core:
                exceptions.append(row["block"])
            if len(exceptions) == args.selected_count - args.riub_core_count:
                break
        selected = sorted(core + exceptions)
    else:
        core, exceptions, selected = [], [], reachable_only
    elapsed = time.perf_counter() - started
    source_files = [
        Path(__file__),
        Path(__file__).with_name("reachable_candidate_acquisition.py"),
        Path(__file__).with_name("probe_reachable_candidates.py"),
        Path(__file__).with_name("pre_generation_diagnostic.py"),
    ]
    result = {
        "method": (
            "RAUBA-transported-reachability-v6"
            if args.transported
            else "RAUBA-upper-bound-core-reachable-exception-v5"
            if args.riub_core_count
            else "QRCA-truncated-optimizer-orbit-v4"
            if args.probe_steps
            else "QRCA-exact-signsgd-reachable-agreement-v3"
            if args.score_geometry == "sign"
            else "QRCA-exact-l2-reachable-agreement-v2"
        ),
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "candidate_input": None,
        "validation_or_test_input": None,
        "dataset": "wikitext-2-raw-v1:train",
        "scoring_context": (
            "deployment task cotangent at quantized-anchor prefixes paired with "
            "candidate reconstruction gradient at floating-source prefixes"
            if args.transported
            else "quantized anchor prefix activations at each probed block"
        ),
        "candidate_training_context": "floating source prefixes per contiguous selected run",
        "context_transfer_assumption": (
            "The task cotangent and its quantizer VJP are measured at deployment-context "
            "inputs, while the reconstruction gradient is measured at the floating-source "
            "inputs used by sparse AutoRound; both act on the same copied quantizer "
            "coordinates. The RIUB core remains a recall hedge, and no equality of the "
            "two prefix distributions is claimed."
        ),
        "configuration": {
            "bits": args.bits,
            "group_size": args.group_size,
            "segments": args.segments,
            "seqlen": args.seqlen,
            "selected_count": args.selected_count,
            "rounding_radius": args.rounding_radius,
            "scale_radius": args.scale_radius,
            "uncertainty_scale": args.uncertainty_scale,
            "score_geometry": args.score_geometry,
            "probe_steps": args.probe_steps,
            "probe_lr": args.probe_lr,
            "transported": args.transported,
            "riub_core_count": args.riub_core_count,
        },
        "selection_rule": (
            "RIUB core plus calibration-UCB exceptions ranked by the exact-anchor-NLL "
            "decrease predicted for the floating-prefix reconstruction step that the "
            "candidate generator actually takes"
            if args.transported
            else "top-K calibration UCB of exact-anchor-NLL linearized improvement at "
            "the lowest-reconstruction state along a disposable truncated SignSGD orbit"
            if args.probe_steps
            else "top-K calibration UCB of the predicted exact-anchor-NLL decrease under AutoRound's actual first SignSGD reconstruction step"
            if args.score_geometry == "sign"
            else "top-K calibration UCB of the predicted exact-anchor-NLL decrease under a trust-normalized reconstruction-gradient step in AutoRound's trainable parameter space"
        ),
        "selected_blocks": selected,
        "reachable_only_blocks": reachable_only,
        "riub_core_blocks": core,
        "reachable_exception_blocks": exceptions,
        "matched_controls": {
            "riub": matched_riub_blocks(args.riub_diagnostic, args.selected_count, depth)
            or self_riub_control,
            "local_error": sorted(
                row["block"]
                for row in sorted(
                    summary,
                    key=lambda row: (-row["reconstruction_norm_mean"], row["block"]),
                )[: args.selected_count]
            ),
            "depth_prefix": list(range(args.selected_count)),
        },
        "physical_gpu": visible,
        "elapsed_seconds": elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "frozen_at_unix": time.time(),
        "audit": {
            "optimizer_updates_executed": (
                args.segments * depth * args.probe_steps
            ),
            "persistent_optimizer_updates_executed": 0,
            "ephemeral_quantizer_updates_executed": (
                args.segments * depth * args.probe_steps
            ),
            "model_checkpoint_written": False,
            "exact_full_anchor_backward_passes": args.segments,
            "floating_source_context_forward_passes": (
                args.segments if args.transported else 0
            ),
            "w3_source_block_vjp_passes": args.segments * depth,
            "ephemeral_quantizer_probe_steps": args.segments * depth * args.probe_steps,
            "deployable_candidate_training_steps": 0,
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_files
        },
        "summary": summary,
        "records": records,
        "interpretation": (
            "Exact full-anchor NLL cotangent with STE-relaxed W3 parameter VJP; "
            "local first-order acquisition certificate, not a global benefit guarantee."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "selected_blocks": selected,
                "matched_controls": result["matched_controls"],
                "elapsed_seconds": elapsed,
                "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
