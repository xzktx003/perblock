#!/usr/bin/env python3
"""Real Qwen3-8B Gate-0 runner for the CPU-only DCEP-Lite prior.

The runner is deliberately narrower than the full DCEP probe.  It performs one
anchor forward/backward pass over WikiText-2 train segments, records compact
activation/cotangent summaries plus FP-source-vs-packed-anchor block
displacements, decodes the deployed W3/G128 code grid once on CPU, and then
calls :mod:`research_propagation.dcep_lite_prior` pure functions.  It never
instantiates AutoRound trainable wrappers, runs per-block VJPs, writes
candidate checkpoints, or reads held-out quality.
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
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.dcep_lite_prior import expand_group_scale, rank_blocks, score_block
from research_propagation.pre_generation_diagnostic import hidden
from research_propagation.probe_block_interaction_router import _input_sha256
from research_propagation.probe_code_pressure_tcap import (
    quantized_modules,
    unpack_anchor_zero_grid,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint


METHOD = "RAUBA-DCEP-Lite-real-packed-prior-gate0"
FIXED_SEED = 20260922


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_one_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("DCEP-Lite real probe requires exactly one visible GPU")
    return visible


def _configure_determinism(seed: int = FIXED_SEED) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _decoder_depth(model: torch.nn.Module) -> int:
    return len(model.model.layers)


def _parse_blocks(value: str | None, depth: int) -> list[int]:
    if value is None or not value.strip():
        return list(range(depth))
    blocks = sorted({int(part.strip()) for part in value.split(",") if part.strip()})
    if not blocks or blocks[0] < 0 or blocks[-1] >= depth:
        raise ValueError(f"blocks must be within [0, {depth - 1}]")
    return blocks


def _dequantize_anchor_weight(
    *,
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deployed dequantized weights plus expanded scale/zero grids.

    ``codes`` are unsigned stored W3 codes in ``0..7``.  The zero-point grid is
    decoded separately from qzeros and is not folded into the code range.
    """

    code_grid = codes.detach().cpu().to(torch.int64)
    if bool((code_grid < 0).any() or (code_grid > 7).any()):
        raise ValueError("packed W3 stored codes must be in unsigned range 0..7")
    scale_grid = expand_group_scale(scales.detach().cpu(), codes=code_grid, group_size=group_size)
    zero_grid = _expand_group_values(zeros.detach().cpu(), codes=code_grid, group_size=group_size)
    return scale_grid.float() * (code_grid.float() - zero_grid.float()), scale_grid, zero_grid


def _expand_group_values(value: torch.Tensor, *, codes: torch.Tensor, group_size: int) -> torch.Tensor:
    """Broadcast per-group values like qzeros; unlike scales, zero is legal."""

    tensor = value.detach().cpu().to(torch.float32)
    out_features, in_features = codes.shape
    groups = math.ceil(in_features / group_size)
    if tensor.numel() == 1:
        expanded = torch.full(codes.shape, float(tensor.item()), dtype=torch.float32)
    elif tuple(tensor.shape) == tuple(codes.shape):
        expanded = tensor
    elif tensor.shape == (out_features, groups):
        expanded = tensor.repeat_interleave(group_size, dim=1)[:, :in_features]
    elif tensor.shape == (groups, out_features):
        expanded = tensor.t().contiguous().repeat_interleave(group_size, dim=1)[:, :in_features]
    elif tensor.ndim == 1 and tensor.numel() == groups:
        expanded = tensor.reshape(1, groups).repeat(out_features, 1)
        expanded = expanded.repeat_interleave(group_size, dim=1)[:, :in_features]
    else:
        raise ValueError(f"group value shape {tuple(tensor.shape)} cannot broadcast to codes {tuple(codes.shape)}")
    if not torch.isfinite(expanded).all():
        raise ValueError("group values must be finite after broadcasting")
    return expanded


def module_payload_from_packed_anchor(
    *,
    name: str,
    anchor_module: torch.nn.Module,
    source_module: torch.nn.Module,
    activation_summary: torch.Tensor,
    gradient_summary: torch.Tensor,
    bits: int,
    group_size: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode one packed qlinear module into a DCEP-Lite score payload."""

    module_bits = int(getattr(anchor_module, "bits", bits))
    module_group_size = int(getattr(anchor_module, "group_size", group_size))
    if module_bits != bits or module_group_size != group_size:
        raise ValueError(f"{name} is not W{bits}/G{group_size}")
    codes = unpack_weight_codes(anchor_module.qweight.detach().cpu()).to(torch.int64)
    expected_shape = (int(anchor_module.outfeatures), int(anchor_module.infeatures))
    if tuple(codes.shape) != expected_shape:
        raise ValueError(f"{name} decoded codes shape {tuple(codes.shape)} != {expected_shape}")
    zeros = unpack_anchor_zero_grid(anchor_module).to(torch.float32)
    scales = anchor_module.scales.detach().cpu().to(torch.float32)
    dequant, scale_grid, zero_grid = _dequantize_anchor_weight(
        codes=codes,
        scales=scales,
        zeros=zeros,
        group_size=module_group_size,
    )
    fp_weight = source_module.weight.detach().cpu().to(torch.float32)
    if fp_weight.shape != dequant.shape:
        raise ValueError(f"{name} source weight shape {tuple(fp_weight.shape)} != {tuple(dequant.shape)}")
    if activation_summary.numel() != codes.shape[1]:
        raise ValueError(f"{name} activation summary length does not match infeatures")
    if gradient_summary.numel() != codes.shape[0]:
        raise ValueError(f"{name} gradient summary length does not match outfeatures")
    payload = {
        "module": name,
        "codes": codes,
        "scale": scales,
        "activation_summary": activation_summary.detach().cpu().to(torch.float32),
        "gradient_summary": gradient_summary.detach().cpu().to(torch.float32),
        "source_anchor_weight_delta": fp_weight - dequant,
    }
    audit = {
        "module": name,
        "codes_shape": list(codes.shape),
        "scales_shape": list(scales.shape),
        "zeros_shape": list(zeros.shape),
        "stored_code_min": int(codes.min().item()),
        "stored_code_max": int(codes.max().item()),
        "zero_min": float(zero_grid.min().item()),
        "zero_max": float(zero_grid.max().item()),
        "scale_abs_mean": float(scale_grid.abs().mean().item()),
        "source_anchor_delta_l2": float((fp_weight - dequant).square().mean().sqrt().item()),
    }
    return payload, audit


def _capture_once(
    *,
    anchor: torch.nn.Module,
    source: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    ids: torch.Tensor,
    block_indices: Sequence[int],
    device: torch.device,
) -> tuple[
    list[float],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    list[float],
    list[float],
]:
    """Run one anchor pass/backward and capture all Gate-0 summaries."""

    depth = _decoder_depth(anchor)
    block_set = {int(block) for block in block_indices}
    source.eval()
    anchor.eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)

    block_displacements: dict[int, torch.Tensor] = {}
    block_cotangents: dict[int, torch.Tensor] = {}
    block_linear = [float("nan")] * depth
    residual_norm = [0.0] * depth
    cotangent_norm = [0.0] * depth
    activation_sums: dict[str, torch.Tensor] = {name: torch.zeros(int(mod.infeatures)) for name, mod in modules.items()}
    gradient_sums: dict[str, torch.Tensor] = {name: torch.zeros(int(mod.outfeatures)) for name, mod in modules.items()}
    module_counts: dict[str, int] = {name: 0 for name in modules}
    handles = []

    def block_hook_for(index: int):
        def hook(_module: torch.nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any], output: Any):
            h = hidden(output)
            if not h.requires_grad:
                h.requires_grad_(True)
            source_block = source.model.layers[index]
            source_block.to(device)
            try:
                with torch.no_grad():
                    source_out = hidden(source_block(*args, **kwargs)).detach().float()
            finally:
                source_block.to("cpu")
            delta = source_out - h.detach().float()
            block_displacements[index] = delta.detach().cpu()
            residual_norm[index] = float(delta.square().mean().sqrt().detach().cpu())

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                grad = gradient.detach().float()
                block_cotangents[index] = grad.detach().cpu()
                cotangent_norm[index] = float(grad.square().mean().sqrt().detach().cpu())
                block_linear[index] = -float((delta * grad).sum().detach().cpu())
                return gradient

            h.register_hook(backward)

        return hook

    def module_hook_for(name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            activation_sums[name] += x.mean(dim=0).detach().cpu()
            module_counts[name] += 1
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                grad = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                gradient_sums[name] += grad.mean(dim=0).detach().cpu()
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for index, layer in enumerate(anchor.model.layers):
            if index in block_set:
                handles.append(layer.register_forward_hook(block_hook_for(index), with_kwargs=True))
        for name, module in modules.items():
            handles.append(module.register_forward_hook(module_hook_for(name)))
        logits = anchor(input_ids=ids, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        )
        anchor.zero_grad(set_to_none=True)
        loss.backward()
        missing_blocks = sorted(block_set - set(block_displacements))
        missing_modules = sorted(name for name, count in module_counts.items() if count == 0)
        if missing_blocks:
            raise RuntimeError(f"no block displacement captured for blocks: {missing_blocks}")
        if missing_modules:
            raise RuntimeError(f"no qlinear summaries captured for modules: {missing_modules[:5]}")
        for name, count in module_counts.items():
            activation_sums[name] /= float(count)
            gradient_sums[name] /= float(count)
        return (
            block_linear,
            block_displacements,
            block_cotangents,
            activation_sums,
            gradient_sums,
            residual_norm,
            cotangent_norm,
        )
    finally:
        for handle in handles:
            handle.remove()
        anchor.zero_grad(set_to_none=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _recall(blocks: Sequence[int], positives: Sequence[int]) -> dict[str, Any]:
    positive_set = {int(block) for block in positives}
    hits = sorted(set(int(block) for block in blocks) & positive_set)
    return {
        "topk": [int(block) for block in blocks],
        "hits": hits,
        "recall": len(hits) / len(positive_set) if positive_set else None,
    }


def _load_historical(path: Path | None) -> list[int]:
    if path is None:
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("historical_positive_blocks", [])
    return sorted(int(block) for block in payload)


def build_result_from_payloads(
    *,
    block_payloads: Mapping[int, Sequence[Mapping[str, Any]]],
    block_linear: Sequence[float],
    residual_norm: Sequence[float],
    cotangent_norm: Sequence[float],
    selected_count: int,
    bits: int,
    group_size: int,
    block_displacements: Mapping[int, torch.Tensor] | None = None,
    block_cotangents: Mapping[int, torch.Tensor] | None = None,
    displacement_weight: float = 0.0,
    historical_positive_blocks: Sequence[int] = (),
) -> dict[str, Any]:
    if block_displacements is None and block_cotangents is None and displacement_weight == 0.0:
        ranked = rank_blocks(
            block_payloads,
            top_k=selected_count,
            bits=bits,
            signed_codes=False,
            group_size=group_size,
        )
    else:
        if block_displacements is None or block_cotangents is None:
            raise ValueError("block_displacements and block_cotangents must be provided together")
        score_rows = [
            score_block(
                int(block),
                modules,
                bits=bits,
                signed_codes=False,
                group_size=group_size,
                block_displacement=block_displacements[int(block)],
                block_cotangent=block_cotangents[int(block)],
                displacement_weight=displacement_weight,
            )
            for block, modules in block_payloads.items()
        ]
        ordered = sorted(score_rows, key=lambda row: (-row.score, row.block))
        ranked = {
            "method": "DCEP-Lite-boundary-response-prior",
            "top_k": int(selected_count),
            "selected_blocks": [row.block for row in ordered[:selected_count]],
            "scores": [row.__dict__ for row in ordered],
            "cost": {
                "candidate_checkpoints_written": 0,
                "autoround_wrappers_instantiated": 0,
                "vjp_calls": 0,
                "heldout_reads": 0,
                "scored_blocks": len(score_rows),
                "scored_modules": sum(int(row.cost["scored_modules"]) for row in score_rows),
                "scored_codes": sum(int(row.cost["scored_codes"]) for row in score_rows),
            },
        }
    candidate_blocks = sorted(int(block) for block in block_payloads)
    signed_linear = sorted(candidate_blocks, key=lambda i: (-float(block_linear[i]), i))[:selected_count]
    local_error = sorted(candidate_blocks, key=lambda i: (-float(residual_norm[i]), i))[:selected_count]
    riub_proxy = sorted(
        candidate_blocks,
        key=lambda i: (-(float(residual_norm[i]) * float(cotangent_norm[i])), i),
    )[:selected_count]
    return {
        **ranked,
        "method": METHOD,
        "selected_blocks": ranked["selected_blocks"],
        "top_k_blocks": ranked["selected_blocks"],
        "controls": {
            "signed_linear": signed_linear,
            "local_error": local_error,
            "riub_proxy": riub_proxy,
        },
        "historical_positive_recall_posthoc": {
            "historical_positive_blocks": list(historical_positive_blocks),
            "dcep_lite": _recall(ranked["selected_blocks"], historical_positive_blocks),
            "signed_linear": _recall(signed_linear, historical_positive_blocks),
            "local_error": _recall(local_error, historical_positive_blocks),
            "riub_proxy": _recall(riub_proxy, historical_positive_blocks),
        },
        "block_linear_displacement_gain": [float(x) for x in block_linear],
        "residual_norm": [float(x) for x in residual_norm],
        "cotangent_norm": [float(x) for x in cotangent_norm],
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.segments != 4 or args.seqlen != 2048:
        raise ValueError("registered real Gate-0 probe must use WikiText-2 train 4x2048")
    if args.selected_count < 1:
        raise ValueError("selected-count must be positive")
    visible = _validate_one_gpu()
    _configure_determinism(args.seed)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    device = torch.device("cuda:0")
    dtype = getattr(torch, args.dtype)
    data_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    data = load_dataset("wikitext", args.task_config, split=args.task_split)
    token_ids = tokenizer(
        "\n\n".join(data["text"]),
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[:, : args.segments * args.seqlen]
    if token_ids.shape[1] != args.segments * args.seqlen:
        raise ValueError("insufficient WikiText-2 train tokens for 4x2048")
    segment_hashes = [
        _input_sha256(token_ids[:, i * args.seqlen : (i + 1) * args.seqlen])
        for i in range(args.segments)
    ]
    data_seconds = time.perf_counter() - data_start

    load_start = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    anchor, _ = load_checkpoint(
        args.anchor,
        loader=args.loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    anchor.eval()
    if hasattr(anchor.config, "use_cache"):
        anchor.config.use_cache = False
    depth = _decoder_depth(anchor)
    if _decoder_depth(source) != depth:
        raise ValueError("source and anchor decoder depths differ")
    block_indices = _parse_blocks(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected-count exceeds probed block count")
    modules = quantized_modules(anchor, block_indices)
    load_seconds = time.perf_counter() - load_start

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    capture_start = time.perf_counter()
    # A [4, 2048] batch retains the full Qwen3 backward graph and exceeds the
    # 80GB card once all block/module hooks are attached.  Process each
    # registered train segment independently and retain only additive summaries;
    # this keeps the method's four-fold coverage while bounding peak memory.
    ids = token_ids.reshape(args.segments, args.seqlen).to(device)
    block_linear = [0.0] * depth
    residual_norm = [0.0] * depth
    cotangent_norm = [0.0] * depth
    activation_summaries = {
        name: torch.zeros(int(module.infeatures)) for name, module in modules.items()
    }
    gradient_summaries = {
        name: torch.zeros(int(module.outfeatures)) for name, module in modules.items()
    }
    block_displacements: dict[int, torch.Tensor] = {}
    block_cotangents: dict[int, torch.Tensor] = {}
    for segment_index in range(args.segments):
        (
            segment_linear,
            segment_displacements,
            segment_cotangents,
            segment_activation,
            segment_gradient,
            segment_residual,
            segment_cotangent_norm,
        ) = _capture_once(
            anchor=anchor,
            source=source,
            modules=modules,
            ids=ids[segment_index : segment_index + 1],
            block_indices=block_indices,
            device=device,
        )
        for block in block_indices:
            block_linear[block] += float(segment_linear[block]) / args.segments
            residual_norm[block] += float(segment_residual[block]) / args.segments
            cotangent_norm[block] += float(segment_cotangent_norm[block]) / args.segments
        for name in modules:
            activation_summaries[name] += segment_activation[name] / args.segments
            gradient_summaries[name] += segment_gradient[name] / args.segments
        # Keep only the last segment's tensors for shape/finite-value audit;
        # the scoring path uses the scalar summaries above.
        block_displacements = segment_displacements
        block_cotangents = segment_cotangents
        del (
            segment_linear,
            segment_displacements,
            segment_cotangents,
            segment_activation,
            segment_gradient,
            segment_residual,
            segment_cotangent_norm,
        )
        gc.collect()
        torch.cuda.empty_cache()
    capture_seconds = time.perf_counter() - capture_start

    score_start = time.perf_counter()
    block_payloads: dict[int, list[dict[str, Any]]] = {block: [] for block in block_indices}
    module_audit = []
    for name, module in modules.items():
        block = int(name.split(".")[2])
        source_module = source.get_submodule(name)
        payload, audit = module_payload_from_packed_anchor(
            name=name,
            anchor_module=module,
            source_module=source_module,
            activation_summary=activation_summaries[name],
            gradient_summary=gradient_summaries[name],
            bits=args.bits,
            group_size=args.group_size,
        )
        block_payloads[block].append(payload)
        module_audit.append(audit)
    historical = _load_historical(args.historical_positive_file)
    ranked = build_result_from_payloads(
        block_payloads=block_payloads,
        block_linear=block_linear,
        residual_norm=residual_norm,
        cotangent_norm=cotangent_norm,
        selected_count=args.selected_count,
        bits=args.bits,
        group_size=args.group_size,
        block_displacements=block_displacements,
        block_cotangents=block_cotangents,
        displacement_weight=args.displacement_weight,
        historical_positive_blocks=historical,
    )
    scoring_seconds = time.perf_counter() - score_start
    elapsed = time.perf_counter() - started
    result = {
        **ranked,
        "status": "ok",
        "source": args.source,
        "anchor": str(Path(args.anchor).resolve()),
        "dataset": f"wikitext:{args.task_config}:{args.task_split}",
        "segments": args.segments,
        "seqlen": args.seqlen,
        "bits": args.bits,
        "group_size": args.group_size,
        "selected_count": args.selected_count,
        "displacement_weight": args.displacement_weight,
        "probed_blocks": block_indices,
        "timing": {
            "data_seconds": data_seconds,
            "model_load_seconds": load_seconds,
            "sequential_forward_backward_capture_seconds": capture_seconds,
            "cpu_static_decode_and_score_seconds": scoring_seconds,
            "elapsed_seconds": elapsed,
        },
        "cuda": {
            "visible_gpu": visible,
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else 0.0,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / (1024**3)
            if torch.cuda.is_available()
            else 0.0,
        },
        "input_audit": {
            "train_segment_sha256": segment_hashes,
            "selection_split": "train",
            "heldout_or_test_read": False,
        },
        "module_static_decode_audit": module_audit,
        "block_displacement_audit": {
            str(block): {
                "displacement_shape": list(block_displacements[block].shape),
                "cotangent_shape": list(block_cotangents[block].shape),
                "linear_gain": float(block_linear[block]),
                "residual_norm": float(residual_norm[block]),
                "cotangent_norm": float(cotangent_norm[block]),
            }
            for block in block_indices
        },
        "audit": {
            "candidate_blocks_materialized": False,
            "candidate_checkpoint_written": False,
            "autoround_wrappers_instantiated": 0,
            "per_block_vjp_calls": 0,
            "optimizer_updates_executed": 0,
            "heldout_or_test_read": False,
            "qlinear_static_decode_only": True,
            "stored_codes_unsigned_0_7": True,
            "selection_frozen_before_heldout": True,
        },
        "protocol": {
            "method": METHOD,
            "seed": args.seed,
            "deterministic_algorithms": True,
            "tf32_allowed": False,
            "source": args.source,
            "anchor": str(Path(args.anchor).resolve()),
            "dataset": f"wikitext:{args.task_config}:{args.task_split}",
            "segments": args.segments,
            "seqlen": args.seqlen,
            "bits": args.bits,
            "group_size": args.group_size,
            "selected_count": args.selected_count,
            "displacement_weight": args.displacement_weight,
            "train_segment_sha256": segment_hashes,
            "code_sha256": {
                path.name: _sha256_file(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("dcep_lite_prior.py"),
                    Path(__file__).with_name("anchor_code_repair.py"),
                )
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output.parent / "protocol.json").write_text(
        json.dumps(result["protocol"], indent=2),
        encoding="utf-8",
    )
    if args.report is not None:
        write_markdown_report(result, args.report)
    del source, anchor, token_ids, ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    """Write a timestamp-friendly experiment report without altering results."""

    path.parent.mkdir(parents=True, exist_ok=True)
    timing = result.get("timing", {})
    audit = result.get("audit", {})
    config_keys = ("source", "anchor", "dataset", "segments", "seqlen", "bits", "group_size", "selected_count")
    config_lines = "\n".join(f"- {key}: {result.get(key)}" for key in config_keys)
    controls = result.get("controls", {})
    content = f"""# DCEP-Lite Gate-0 真实 packed prior 报告

## 实验目的

验证 DCEP-Lite 能否在不生成候选块、不写 checkpoint、不读取 held-out 的条件下，用一次 anchor forward/backward 和静态 packed W3/G128 解码得到候选块排序。

## 实验原理

DCEP-Lite 在 unsigned stored code 0..7 的离散邻居上打分：只允许合法的一步 code move，并用 qzero/scales 静态反量化得到 source-anchor 方向；任务响应来自 anchor 训练折的 activation/cotangent 摘要。

## 实验步骤

1. 读取 WikiText-2 train 4×2048 输入并记录 segment hash。
2. 加载 FP source 和 packed AutoRound W3/G128 anchor，校验单张可见 GPU。
3. 执行一次 anchor forward/backward，捕获 block output displacement/cotangent 与 qlinear activation/gradient 摘要。
4. CPU 解码 qweight/qzeros/scales，调用 DCEP-Lite 纯函数排序，并输出 signed-linear/local-error/RIUB 对照。

## 实验配置

{config_lines}

## 实验结果

- selected_blocks: {result.get("selected_blocks")}
- controls: {json.dumps(controls, ensure_ascii=False)}
- elapsed_seconds: {timing.get("elapsed_seconds")}
- capture_seconds: {timing.get("sequential_forward_backward_capture_seconds")}
- score_seconds: {timing.get("cpu_static_decode_and_score_seconds")}

## 审计

- candidate_checkpoint_written: {audit.get("candidate_checkpoint_written")}
- autoround_wrappers_instantiated: {audit.get("autoround_wrappers_instantiated")}
- per_block_vjp_calls: {audit.get("per_block_vjp_calls")}
- heldout_or_test_read: {audit.get("heldout_or_test_read")}
- stored_codes_unsigned_0_7: {audit.get("stored_codes_unsigned_0_7")}
"""
    path.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=4)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, default=6)
    parser.add_argument("--blocks", default=None)
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--loader", default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--seed", type=int, default=FIXED_SEED)
    parser.add_argument("--displacement-weight", type=float, default=0.0)
    parser.add_argument("--historical-positive-file", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = run_probe(args)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "selected_blocks": result["selected_blocks"],
                "controls": result["controls"],
                "elapsed_seconds": result["timing"]["elapsed_seconds"],
                "audit": result["audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
