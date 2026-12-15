#!/usr/bin/env python3
"""Discrete code-event prior probe for RAUBA Gate-0.

This is a calibration-only shortlist stage.  For each screened decoder block it
captures floating-source training contexts, wraps a copied block with
AutoRound's real W3/G128 trainable quantizer, computes the batch-averaged first
reconstruction SignSGD step, and scores that *virtual* step with anchor
cotangent gradients measured on train-fold inputs.  It never runs suffix
counterfactual replay, never writes candidate checkpoints, and never reads
held-out validation/test quality.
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
import sys
import time
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_ROOT = CODE_ROOT / "research_rkd"
for _path in (
    CODE_ROOT,
    RESEARCH_ROOT / "research_0605" / "scripts",
    RESEARCH_ROOT / "research_0608" / "scripts",
    RESEARCH_ROOT / "research_0609" / "scripts",
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from research_propagation.discrete_code_event_prior import robust_fold_score  # noqa: E402
from research_propagation.pre_generation_diagnostic import hidden  # noqa: E402
from research_propagation.probe_exact_reachable_candidates import (  # noqa: E402
    capture_anchor_cotangents,
    configure_w3_linears,
    tree_detach_to,
)
from research_propagation.probe_reachable_candidates import (  # noqa: E402
    trainable_quantizer_entries,
)
from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: E402
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAST_LR,
    DEFAULT_LR_HORIZON,
    DEFAULT_PEAK_LR,
    FIXED_REPRODUCIBILITY_SEED,
    REQUIRED_SEQLEN,
    REQUIRED_SEGMENTS,
    _align_qdq_weight_and_importance,
    _average_linear_imatrix,
    _attach_imatrix,
    _decoder_layers,
    _load_token_segments,
    _load_wikitext_segments,
    _parse_block_indices,
    average_reconstruction_gradients,
    block_one_step_lr,
    capture_layer_contexts,
    first_cosine_lr,
    require_exactly_one_visible_gpu,
)


METHOD = "RAUBA-DCEP-discrete-code-event-prior-gate0"


def sha256_tensor(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    raw_bytes = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw_bytes).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, required=True)
    parser.add_argument("--seqlen", type=int, required=True)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, required=True)
    parser.add_argument(
        "--blocks",
        default=None,
        help="Optional comma-separated decoder block indices to probe (default: all blocks).",
    )
    parser.add_argument("--source-dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--middle-lr", type=float, default=DEFAULT_PEAK_LR)
    parser.add_argument("--last-lr", type=float, default=DEFAULT_LAST_LR)
    parser.add_argument("--lr-horizon", type=int, default=DEFAULT_LR_HORIZON)
    parser.add_argument("--standard-error-weight", type=float, default=1.0)
    parser.add_argument("--min-events", type=int, default=1)
    parser.add_argument("--event-penalty-weight", type=float, default=0.0)
    parser.add_argument("--concentration-weight", type=float, default=0.0)
    parser.add_argument("--sign-weight", type=float, default=0.0)
    parser.add_argument("--response-weight", type=float, default=0.0)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser.parse_args()


def _as_hidden(output: Any) -> torch.Tensor:
    return hidden(output)


def _expand_group_tensor_like(
    value: torch.Tensor | float,
    *,
    like: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Broadcast scalar/per-group scale tensors to an AutoRound value grid."""

    if isinstance(value, (float, int)):
        return torch.full_like(like, float(value), dtype=torch.float32)
    tensor = value.detach().to(device=like.device, dtype=torch.float32)
    if tensor.numel() == 1:
        return torch.full_like(like, float(tensor.item()), dtype=torch.float32)
    if tensor.shape == like.shape:
        return tensor
    out_features, padded_in = like.shape
    groups = math.ceil(padded_in / group_size)
    if tensor.shape == (out_features, groups):
        expanded = tensor.repeat_interleave(group_size, dim=1)
    elif tensor.shape == (groups, out_features):
        expanded = tensor.t().contiguous().repeat_interleave(group_size, dim=1)
    elif tensor.ndim == 1 and tensor.numel() == groups:
        expanded = tensor.reshape(1, groups).repeat(out_features, 1).repeat_interleave(group_size, dim=1)
    else:
        raise RuntimeError(
            f"cannot expand scale tensor {tuple(tensor.shape)} to value grid {tuple(like.shape)}"
        )
    if expanded.shape[1] < padded_in:
        expanded = F.pad(expanded, (0, padded_in - expanded.shape[1]))
    return expanded[:, :padded_in]


def _signed_w3_codes(
    wrapper: torch.nn.Module,
    *,
    value: torch.Tensor,
    min_scale: torch.Tensor,
    max_scale: torch.Tensor,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if not hasattr(wrapper, "orig_layer") or not hasattr(wrapper.orig_layer, "weight"):
        raise RuntimeError("AutoRound wrapper must expose orig_layer.weight")
    weight, _importance, transposed = _align_qdq_weight_and_importance(
        wrapper.orig_layer,
        value,
        None,
    )
    weight = weight.detach().to(device=value.device, dtype=torch.float32)
    # Mirror ``auto_round.data_type.int.quant_tensor_sym`` exactly.  The
    # wrapped block uses per-group extrema (``weight_min``/``weight_max``),
    # then applies the tunable min/max coefficients before deriving the signed
    # scale.  Merely dividing by ``init_scale`` would silently turn most W3
    # codes into zero and make the event prior meaningless.
    weight_min = getattr(wrapper, "weight_min", None)
    weight_max = getattr(wrapper, "weight_max", None)
    if weight_min is None or weight_max is None:
        raise RuntimeError("wrapped W3 layer is missing weight_min/weight_max")
    weight_min = weight_min.detach().to(device=value.device, dtype=torch.float32).reshape(-1)
    weight_max = weight_max.detach().to(device=value.device, dtype=torch.float32).reshape(-1)
    min_coeff = min_scale.detach().to(device=value.device, dtype=torch.float32).reshape(-1)
    max_coeff = max_scale.detach().to(device=value.device, dtype=torch.float32).reshape(-1)
    if min_coeff.numel() != weight_min.numel() or max_coeff.numel() != weight_max.numel():
        raise RuntimeError(
            "W3 scale coefficients do not match quantizer groups: "
            f"min={min_coeff.numel()} max={max_coeff.numel()} extrema={weight_min.numel()}"
        )
    min_abs = -(weight_min * min_coeff)
    max_abs = weight_max * max_coeff
    max_v = (2 * (max_abs < min_abs).to(torch.int16) - 1).float() * torch.maximum(
        max_abs, min_abs
    )
    maxq = 2 ** (bits - 1)
    scale = max_v / maxq
    scale = torch.where(
        scale < 0,
        torch.clamp(scale, max=-1e-5),
        torch.clamp(scale, min=1e-5),
    )
    scale_grid = scale.reshape(-1, 1).expand_as(weight)
    codes = torch.round(weight / scale_grid + value.detach().float()).clamp(-maxq, maxq - 1)
    return codes.to(torch.int16), scale_grid.detach().float(), transposed


def _quantizer_state(block: torch.nn.Module, *, bits: int, group_size: int) -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for module_name, module in block.named_modules():
        params = getattr(module, "params", None)
        if not isinstance(params, dict) or "value" not in params or "max_scale" not in params:
            continue
        codes, scale, transposed = _signed_w3_codes(
            module,
            value=params["value"],
            min_scale=params.get("min_scale", torch.ones_like(params["max_scale"])),
            max_scale=params["max_scale"],
            bits=bits,
            group_size=group_size,
        )
        states[module_name] = {
            "codes": codes.detach().cpu(),
            "scale": scale.detach().cpu(),
            "transposed_weight_layout": transposed,
            "shape": list(codes.shape),
        }
    if not states:
        raise RuntimeError("wrapped block exposed no W3 quantizer states")
    return states


def _module_event_summaries(
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if set(before) != set(after):
        raise RuntimeError("quantizer module sets changed across virtual update")
    rows = []
    total_values = 0
    total_events = 0
    max_module_events = 0
    total_abs_scale_delta = 0.0
    for name in sorted(before):
        before_codes = before[name]["codes"]
        after_codes = after[name]["codes"]
        if before_codes.shape != after_codes.shape:
            raise RuntimeError(f"code shape changed for {name}")
        delta = after_codes.to(torch.int16) - before_codes.to(torch.int16)
        nonzero = delta != 0
        event_count = int(nonzero.sum().item())
        total = int(delta.numel())
        scale_delta = after[name]["scale"].float() - before[name]["scale"].float()
        rows.append(
            {
                "module": name,
                "shape": before[name]["shape"],
                "transposed_weight_layout": bool(before[name]["transposed_weight_layout"]),
                "code_event_count": event_count,
                "code_event_fraction": event_count / max(total, 1),
                "positive_code_events": int((delta > 0).sum().item()),
                "negative_code_events": int((delta < 0).sum().item()),
                "mean_abs_scale_delta": float(scale_delta.abs().mean().item()),
                "max_abs_scale_delta": float(scale_delta.abs().max().item()),
            }
        )
        total_values += total
        total_events += event_count
        max_module_events = max(max_module_events, event_count)
        total_abs_scale_delta += float(scale_delta.abs().sum().item())
    stats = {
        "total_code_values": float(total_values),
        "code_event_count": float(total_events),
        "code_event_fraction": total_events / max(total_values, 1),
        "module_concentration": max_module_events / max(total_events, 1),
        "mean_abs_scale_delta": total_abs_scale_delta / max(total_values, 1),
    }
    return rows, stats


def _parameter_snapshot(entries: Sequence[tuple[str, str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, _group, parameter in entries}


def _parameter_delta(
    before: Mapping[str, torch.Tensor],
    entries: Sequence[tuple[str, str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach() - before[name].to(parameter.device, dtype=parameter.dtype)
        for name, _group, parameter in entries
    }


def _consumer_gradients_for_fold(
    block: torch.nn.Module,
    anchor_record: Mapping[str, Any],
    entries: Sequence[tuple[str, str, torch.Tensor]],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    args = tree_detach_to(anchor_record["args"], device)
    kwargs = tree_detach_to(anchor_record["kwargs"], device)
    cotangent = tree_detach_to(anchor_record["gradient"], device).float()
    output = _as_hidden(block(*args, **kwargs)).float()
    if output.shape != cotangent.shape:
        raise ValueError("consumer output and anchor cotangent shapes differ")
    linearization = (output * cotangent).sum()
    gradients = torch.autograd.grad(
        linearization,
        tuple(parameter for _name, _group, parameter in entries),
        retain_graph=False,
        allow_unused=True,
    )
    result = {
        name: (torch.zeros_like(parameter) if gradient is None else gradient.detach())
        for (name, _group, parameter), gradient in zip(entries, gradients)
    }
    del args, kwargs, cotangent, output, linearization, gradients
    return result


def _linearized_gain(
    consumer_gradients: Mapping[str, torch.Tensor],
    parameter_delta: Mapping[str, torch.Tensor],
) -> float:
    gain = 0.0
    for name, gradient in consumer_gradients.items():
        gain -= float((gradient.float() * parameter_delta[name].to(gradient.device).float()).sum().detach())
    return gain


def _discrete_parameter_delta(
    entries: Sequence[tuple[str, str, torch.Tensor]],
    before: Mapping[str, Mapping[str, Any]],
    after: Mapping[str, Mapping[str, Any]],
    continuous_delta: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Replace the rounding-variable step by the realized integer code event.

    AutoRound's STE gradient is taken with respect to ``value``.  Using the
    raw SignSGD displacement there would reduce DCEP to another continuous
    proxy.  For ``*.value`` we therefore use the exact signed code difference
    between the pre/post virtual endpoints; min/max-scale parameters retain
    their physical coefficient displacement.
    """
    result: dict[str, torch.Tensor] = {}
    for name, _group, parameter in entries:
        if name.endswith(".value"):
            module_name = name[: -len(".value")]
            if module_name not in before or module_name not in after:
                raise RuntimeError(f"missing quantizer state for {name}")
            code_delta = after[module_name]["codes"].to(
                device=parameter.device, dtype=parameter.dtype
            ) - before[module_name]["codes"].to(
                device=parameter.device, dtype=parameter.dtype
            )
            if code_delta.shape != parameter.shape:
                raise RuntimeError(
                    f"code event shape mismatch for {name}: "
                    f"{tuple(code_delta.shape)} vs {tuple(parameter.shape)}"
                )
            result[name] = code_delta
        else:
            result[name] = continuous_delta[name]
    return result


def _sign_agreement(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    positives = sum(1 for value in values if value > 0)
    negatives = sum(1 for value in values if value < 0)
    return max(positives, negatives) / len(values)


def _score_dcep_block(
    source_block: torch.nn.Module,
    *,
    source_records: Sequence[Mapping[str, Any]],
    anchor_records: Sequence[Mapping[str, Any]],
    block_index: int,
    depth: int,
    device: torch.device,
    bits: int,
    group_size: int,
    middle_lr: float,
    last_lr: float,
    score_args: argparse.Namespace,
) -> dict[str, Any]:
    from auto_round.alg_ext import wrapper_block_v2

    if len(source_records) != len(anchor_records) or not source_records:
        raise ValueError("DCEP requires matching non-empty source and anchor folds")
    block = deepcopy(source_block).to(device).eval()
    for parameter in block.parameters():
        parameter.requires_grad_(False)
    imatrix = _average_linear_imatrix(block, source_records, device=device)
    imatrix_count = _attach_imatrix(block, imatrix)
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
    parameters = tuple(parameter for _name, _group, parameter in entries)

    gradients, reconstruction_before = average_reconstruction_gradients(
        block,
        source_records,
        parameters,
        device=device,
    )
    before_params = _parameter_snapshot(entries)
    before_state = _quantizer_state(block, bits=bits, group_size=group_size)
    fold_gradients = [
        _consumer_gradients_for_fold(block, record, entries, device=device)
        for record in anchor_records
    ]
    lr = block_one_step_lr(block_index, depth=depth, middle_lr=middle_lr, last_lr=last_lr)
    with torch.no_grad():
        for (_name, _group, parameter), gradient in zip(entries, gradients):
            if gradient is not None:
                parameter.add_(torch.sign(gradient), alpha=-lr)
    after_state = _quantizer_state(block, bits=bits, group_size=group_size)
    parameter_delta = _parameter_delta(before_params, entries)
    discrete_delta = _discrete_parameter_delta(
        entries,
        before_state,
        after_state,
        parameter_delta,
    )
    module_events, event_stats = _module_event_summaries(before_state, after_state)
    fold_gains = [_linearized_gain(gradients_for_fold, discrete_delta) for gradients_for_fold in fold_gradients]
    response_norm = math.sqrt(
        sum(
            float(delta.float().square().sum().detach())
            for delta in parameter_delta.values()
        )
    )
    robust = robust_fold_score(
        fold_gains,
        standard_error_weight=score_args.standard_error_weight,
        min_events=score_args.min_events,
        event_count=int(event_stats["code_event_count"]),
        event_penalty_weight=score_args.event_penalty_weight,
        module_concentration=float(event_stats["module_concentration"]),
        concentration_weight=score_args.concentration_weight,
        sign_agreement=_sign_agreement(fold_gains),
        sign_weight=score_args.sign_weight,
        response_norm=response_norm,
        response_weight=score_args.response_weight,
    )
    row = {
        "block": block_index,
        "score": robust.__dict__,
        "fold_gains": fold_gains,
        "first_lr": lr,
        "optimizer": "SignSGD",
        "optimizer_steps": 1,
        "averaged_gradient_segments": len(source_records),
        "huber_delta": DEFAULT_HUBER_DELTA,
        "reconstruction_loss_before_step": reconstruction_before,
        "events": {
            **event_stats,
            "modules": module_events,
        },
        "linear_count": linear_count,
        "imatrix_linear_count": imatrix_count,
        "rounding_parameter_numel": sum(
            parameter.numel() for _name, group, parameter in entries if group == "rounding"
        ),
        "scale_parameter_numel": sum(
            parameter.numel() for _name, group, parameter in entries if group == "scale"
        ),
        "parameter_delta_l2": response_norm,
        "discrete_value_delta_l1": float(
            sum(delta.abs().sum().detach().item() for name, delta in discrete_delta.items() if name.endswith(".value"))
        ),
    }
    del block, imatrix, gradients, before_state, after_state, fold_gradients, parameter_delta
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.segments, args.seqlen, args.selected_count, args.bits, args.group_size) <= 0:
        raise ValueError("DCEP probe sizes must be positive")
    if args.segments > REQUIRED_SEGMENTS or args.seqlen != REQUIRED_SEQLEN:
        raise ValueError("DCEP probe requires 1..4 train-fold inputs, each with seqlen 2048")
    torch.manual_seed(FIXED_REPRODUCIBILITY_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXED_REPRODUCIBILITY_SEED)
    torch.use_deterministic_algorithms(True)
    visible = require_exactly_one_visible_gpu()
    started = time.perf_counter()
    device = torch.device("cuda:0")
    first_middle_lr = first_cosine_lr(peak_lr=args.middle_lr, horizon=args.lr_horizon)
    first_last_lr = first_cosine_lr(peak_lr=args.last_lr, horizon=args.lr_horizon)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    source_segments = _load_token_segments(
        tokenizer,
        dataset_name=args.source_dataset,
        split=args.source_split,
        segments=args.segments,
        seqlen=args.seqlen,
    )
    task_segments = _load_wikitext_segments(tokenizer, args)
    input_hashes = {
        "source_segments_sha256": sha256_tensor(source_segments),
        "task_segments_sha256": sha256_tensor(task_segments),
    }

    reference = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    reference.to(device)
    source_contexts = []
    for segment_index in range(args.segments):
        _source_nll, records = capture_layer_contexts(
            reference,
            source_segments[segment_index : segment_index + 1].to(device),
        )
        source_contexts.append(records)
    reference.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    depth = len(_decoder_layers(anchor))
    if len(_decoder_layers(reference)) != depth:
        raise ValueError("source and anchor decoder depths differ")
    block_indices = _parse_block_indices(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected count exceeds the number of probed blocks")

    torch.cuda.reset_peak_memory_stats()
    anchor_nlls = []
    anchor_contexts = []
    for segment_index in range(args.segments):
        task_input = task_segments[segment_index : segment_index + 1].to(device)
        anchor.zero_grad(set_to_none=True)
        anchor_nll, anchor_records = capture_anchor_cotangents(anchor, task_input)
        anchor_nlls.append(anchor_nll)
        anchor_contexts.append(anchor_records)
        anchor.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()

    block_rows = []
    for block_index in block_indices:
        row = _score_dcep_block(
            reference.model.layers[block_index],
            source_records=[
                source_contexts[segment_index][block_index]
                for segment_index in range(args.segments)
            ],
            anchor_records=[
                anchor_contexts[segment_index][block_index]
                for segment_index in range(args.segments)
            ],
            block_index=block_index,
            depth=depth,
            device=device,
            bits=args.bits,
            group_size=args.group_size,
            middle_lr=first_middle_lr,
            last_lr=first_last_lr,
            score_args=args,
        )
        block_rows.append(row)
        gc.collect()
        torch.cuda.empty_cache()

    ranked = sorted(block_rows, key=lambda row: (-float(row["score"]["score"]), int(row["block"])))
    top_k = [int(row["block"]) for row in ranked[: args.selected_count]]
    elapsed = time.perf_counter() - started
    source_files = [
        Path(__file__),
        Path(__file__).with_name("discrete_code_event_prior.py"),
    ]
    result: dict[str, Any] = {
        "method": METHOD,
        "source": str(Path(args.source).resolve()),
        "anchor": str(Path(args.anchor).resolve()),
        "candidate_input": None,
        "materialized_candidate_model": None,
        "validation_or_test_input": None,
        "dataset": (
            f"{args.source_dataset}:{args.source_split} reconstruction + "
            f"{args.task_dataset}/{args.task_config}:{args.task_split} anchor-cotangent folds"
        ),
        "config": {
            "bits": args.bits,
            "group_size": args.group_size,
            "segments": args.segments,
            "seqlen": args.seqlen,
            "probed_blocks": block_indices,
            "selected_count": args.selected_count,
            "optimizer": "SignSGD",
            "fixed_reproducibility_seed": FIXED_REPRODUCIBILITY_SEED,
            "deterministic_algorithms": True,
            "ephemeral_optimizer_steps_per_block": 1,
            "source_gradient_batch_size": args.segments,
            "fold_cotangent_scores_per_block": args.segments,
            "middle_lr": args.middle_lr,
            "last_lr": args.last_lr,
            "lr_horizon": args.lr_horizon,
            "first_middle_lr": first_middle_lr,
            "first_last_lr": first_last_lr,
            "score": {
                "standard_error_weight": args.standard_error_weight,
                "min_events": args.min_events,
                "event_penalty_weight": args.event_penalty_weight,
                "concentration_weight": args.concentration_weight,
                "sign_weight": args.sign_weight,
                "response_weight": args.response_weight,
            },
            "selection_rule": (
                "rank blocks by robust_fold_score over consumer-gradient linearized gains "
                "for the average reconstruction SignSGD step, audited by actual W3/G128 "
                "signed code/scale events; retain top-K without suffix replay"
            ),
        },
        "top_k_blocks": top_k,
        "physical_gpu": visible,
        "cost": {
            "elapsed_seconds": elapsed,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        },
        "frozen_at_unix": time.time(),
        "input_hashes": input_hashes,
        "anchor_nlls": anchor_nlls,
        "audit": {
            "optimizer_updates_executed": len(block_indices),
            "ephemeral_optimizer_steps": len(block_indices),
            "deployable_candidate_training_steps": 0,
            "model_checkpoint_written": False,
            "suffix_counterfactual_replays": 0,
            "heldout_or_test_quality_reads": 0,
            "exact_anchor_backward_passes": args.segments,
            "floating_source_context_forward_passes": args.segments,
            "w3_wrapped_source_blocks": len(block_indices),
            "gpu_step_audit": {
                "exactly_one_visible_gpu": True,
                "visible_physical_gpu": visible,
                "torch_cuda_device_count": torch.cuda.device_count(),
                "virtual_optimizer": "one SignSGD update per probed copied block",
            },
        },
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files
        },
        "blocks": block_rows,
        "ranked_blocks": [
            {
                "rank": rank + 1,
                "block": int(row["block"]),
                "score": float(row["score"]["score"]),
                "mean_gain": float(row["score"]["mean_gain"]),
                "code_event_count": int(row["events"]["code_event_count"]),
                "code_event_fraction": float(row["events"]["code_event_fraction"]),
            }
            for rank, row in enumerate(ranked)
        ],
        "interpretation": (
            "DCEP is a candidate-free Gate-0 prior: it estimates whether the real "
            "deployable W3/G128 code endpoint of a one-step reconstruction update is "
            "both reachable and aligned with anchor task cotangents. It is a shortlist "
            "signal only, not final SOTA or validation/test evidence."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main() -> None:
    result = run(parse_args())
    print(
        json.dumps(
            {
                "top_k_blocks": result["top_k_blocks"],
                "elapsed_seconds": result["cost"]["elapsed_seconds"],
                "peak_cuda_allocated_bytes": result["cost"]["peak_cuda_allocated_bytes"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
