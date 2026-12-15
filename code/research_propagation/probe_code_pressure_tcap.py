#!/usr/bin/env python3
"""Candidate-free Code-Pressure Gate-0 block pre-screen for RAUBA/TCAP.

This runner ranks decoder blocks from train-fold statistics only.  It loads a
floating source model and an existing packed W3/G128 anchor, captures anchor
module input activations plus output cotangents, decodes the anchor qweight
codes, and scores legal adjacent code moves with
``legal_signed_code_pressure``.  It deliberately does not use AutoRound wrapper
blocks, quantizer VJP, suffix replay, screen/test data, or candidate
checkpoints.
"""

from __future__ import annotations

import argparse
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
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from research_propagation.anchor_code_repair import pack_weight_codes, unpack_weight_codes  # noqa: E402
from research_propagation.code_pressure_prior import (  # noqa: E402
    CodePressureAction,
    CodePressureSummary,
    legal_signed_code_pressure,
)
from research_propagation.compose_gptq_blocks import _unpack_zero_codes  # noqa: E402
from research_propagation.probe_tcap_suffix_counterfactual import (  # noqa: E402
    FIXED_REPRODUCIBILITY_SEED,
    REQUIRED_SEQLEN,
    REQUIRED_SEGMENTS,
    _decoder_layers,
    _load_wikitext_segments,
    _parse_block_indices,
)
from research_propagation.select_counterfactual_blocks import load_checkpoint  # noqa: E402


METHOD = "RAUBA-CodePressure-packed-W3-train-fold-gate0"
GATE0_PREP_SECONDS_TARGET = 120.0
DEFAULT_TOPK_RECALL_VALUES = (4, 6, 8)


def sha256_tensor(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_exactly_one_visible_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.device_count() != 1 or not visible or "," in visible:
        raise ValueError("Code-Pressure Gate-0 requires exactly one visible physical GPU")
    return visible


def parse_historical_positive_blocks(value: str | Path | None) -> list[int]:
    if value is None:
        return []
    path = Path(value)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        blocks = payload
    elif isinstance(payload, Mapping):
        for key in ("positive_blocks", "historical_positive_blocks", "tcap_positive_blocks", "blocks"):
            if key in payload:
                blocks = payload[key]
                break
        else:
            raise ValueError("historical positive JSON must contain a block list")
    else:
        raise ValueError("historical positive JSON must be a list or object")
    parsed = sorted({int(block) for block in blocks})
    if any(block < 0 for block in parsed):
        raise ValueError("historical positive blocks must be nonnegative")
    return parsed


def topk_overlap_report(
    ranked_blocks: Sequence[int],
    positives: Sequence[int],
    *,
    topk_values: Sequence[int] = DEFAULT_TOPK_RECALL_VALUES,
) -> list[dict[str, Any]]:
    positive_set = {int(block) for block in positives}
    rows = []
    for k in topk_values:
        if k <= 0:
            raise ValueError("top-k recall values must be positive")
        prefix = [int(block) for block in ranked_blocks[:k]]
        hits = [block for block in prefix if block in positive_set]
        rows.append(
            {
                "k": int(k),
                "topk": prefix,
                "hits": hits,
                "hit_count": len(hits),
                "positive_count": len(positive_set),
                "recall": len(hits) / len(positive_set) if positive_set else None,
            }
        )
    return rows


def action_to_json(action: CodePressureAction) -> dict[str, Any]:
    return {
        "row": action.row,
        "column": action.column,
        "group": action.group,
        "direction": action.direction,
        "task_gain": action.task_gain,
        "residual_gain": action.residual_gain,
        "joint_gain": action.joint_gain,
        "response_energy": action.response_energy,
        "normalized_pressure": action.normalized_pressure,
        "lower_pressure_bound": action.lower_pressure_bound,
        "upper_pressure_bound": action.upper_pressure_bound,
    }


def summary_to_json(
    summary: CodePressureSummary,
    *,
    action_preview_limit: int,
) -> dict[str, Any]:
    return {
        "stable_score": summary.stable_score,
        "lower_pressure_bound": summary.lower_pressure_bound,
        "upper_pressure_bound": summary.upper_pressure_bound,
        "mean_fold_gain": summary.mean_fold_gain,
        "standard_error": summary.standard_error,
        "legal_actions": summary.legal_actions,
        "positive_actions": summary.positive_actions,
        "selected_action_count": len(summary.selected_actions),
        "selected_joint_gain": summary.selected_joint_gain,
        "selected_task_gain": summary.selected_task_gain,
        "selected_residual_gain": summary.selected_residual_gain,
        "selected_response_energy": summary.selected_response_energy,
        "activation_normalizer": summary.activation_normalizer,
        "folds": summary.folds,
        "selected_actions_preview": [
            action_to_json(action) for action in summary.selected_actions[:action_preview_limit]
        ],
    }


def aggregate_block_modules(
    module_rows: Sequence[Mapping[str, Any]],
    *,
    eps: float,
) -> dict[str, Any]:
    if not module_rows:
        raise ValueError("cannot aggregate an empty block")
    lower = sum(float(row["summary"]["lower_pressure_bound"]) for row in module_rows)
    upper = sum(float(row["summary"]["upper_pressure_bound"]) for row in module_rows)
    mean = sum(float(row["summary"]["mean_fold_gain"]) for row in module_rows)
    se = math.sqrt(sum(float(row["summary"]["standard_error"]) ** 2 for row in module_rows))
    response = sum(float(row["summary"]["selected_response_energy"]) for row in module_rows)
    stable = lower / math.sqrt(max(response, 0.0) + eps)
    return {
        "block": int(module_rows[0]["block"]),
        "module_count": len(module_rows),
        "block_stable_score": stable,
        "block_lower_pressure_bound": lower,
        "block_upper_pressure_bound": upper,
        "block_mean_fold_gain": mean,
        "block_standard_error_l2": se,
        "selected_response_energy": response,
        "selected_action_count": sum(int(row["summary"]["selected_action_count"]) for row in module_rows),
        "positive_actions": sum(int(row["summary"]["positive_actions"]) for row in module_rows),
        "legal_actions": sum(int(row["summary"]["legal_actions"]) for row in module_rows),
        "module_code_budget": sum(int(row["code_budget"]) for row in module_rows),
        "modules": list(module_rows),
    }


def aggregate_module_folds(
    fold_rows: Sequence[Mapping[str, Any]],
    *,
    standard_error_weight: float,
    eps: float,
) -> dict[str, Any]:
    if not fold_rows:
        raise ValueError("cannot aggregate an empty module")
    module = str(fold_rows[0]["module"])
    block = int(fold_rows[0]["block"])
    if any(str(row["module"]) != module or int(row["block"]) != block for row in fold_rows):
        raise ValueError("module fold rows must belong to one module")
    gains = torch.tensor(
        [float(row["summary"]["selected_joint_gain"]) for row in fold_rows],
        dtype=torch.float64,
    )
    responses = torch.tensor(
        [float(row["summary"]["selected_response_energy"]) for row in fold_rows],
        dtype=torch.float64,
    )
    mean = float(gains.mean().item())
    se = float(gains.std(unbiased=True).item() / math.sqrt(len(gains))) if len(gains) > 1 else 0.0
    lower = mean - float(standard_error_weight) * se
    upper = mean + float(standard_error_weight) * se
    response = float(responses.mean().clamp_min(0.0).item())
    stable = lower / math.sqrt(response + eps)
    first = fold_rows[0]
    return {
        "module": module,
        "block": block,
        "local_name": first["local_name"],
        "code_budget": int(first["code_budget"]),
        "codes_shape": first["codes_shape"],
        "scales_shape": first["scales_shape"],
        "qzeros_shape": first["qzeros_shape"],
        "zero_offset_rule": first["zero_offset_rule"],
        "summary": {
            "stable_score": stable,
            "lower_pressure_bound": lower,
            "upper_pressure_bound": upper,
            "mean_fold_gain": mean,
            "standard_error": se,
            "legal_actions": sum(int(row["summary"]["legal_actions"]) for row in fold_rows),
            "positive_actions": sum(int(row["summary"]["positive_actions"]) for row in fold_rows),
            "selected_action_count": sum(
                int(row["summary"]["selected_action_count"]) for row in fold_rows
            ),
            "selected_joint_gain": mean,
            "selected_task_gain": sum(
                float(row["summary"]["selected_task_gain"]) for row in fold_rows
            )
            / len(fold_rows),
            "selected_residual_gain": sum(
                float(row["summary"]["selected_residual_gain"]) for row in fold_rows
            )
            / len(fold_rows),
            "selected_response_energy": response,
            "activation_normalizer": math.sqrt(response + eps),
            "folds": len(fold_rows),
            "selected_actions_preview": [],
        },
        "fold_summaries": list(fold_rows),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Forbidden paths: no wrapper_block_v2, no quantizer VJP, no suffix replay, "
            "no screen/test quality, and no candidate checkpoints."
        ),
    )
    parser.add_argument("--source", required=True, help="Floating source model path or HF id.")
    parser.add_argument("--anchor", required=True, help="Packed W3/G128 anchor checkpoint path.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=REQUIRED_SEGMENTS)
    parser.add_argument("--seqlen", type=int, default=REQUIRED_SEQLEN)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, default=6)
    parser.add_argument("--blocks", default=None, help="Optional ascending comma-separated block list.")
    parser.add_argument("--task-dataset", default="wikitext")
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--bits", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--code-fraction", type=float, default=1e-4)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--standard-error-weight", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--loader", choices=("transformers", "gptqmodel"), default="transformers")
    parser.add_argument("--gptq-backend", default="torch")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--historical-positive-blocks-json", type=Path)
    parser.add_argument("--action-preview-limit", type=int, default=3)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if min(args.segments, args.seqlen, args.selected_count, args.bits, args.group_size) <= 0:
        raise ValueError("segments, seqlen, k, bits, and group-size must be positive")
    if args.segments > REQUIRED_SEGMENTS or args.seqlen != REQUIRED_SEQLEN:
        raise ValueError("Code-Pressure Gate-0 requires 1..4 train folds at seqlen=2048")
    if args.bits != 3 or args.group_size != 128:
        raise ValueError("this runner is registered for packed W3/G128 anchors")
    if not 0.0 < float(args.code_fraction) <= 0.01:
        raise ValueError("code-fraction must be in (0, 0.01]")
    if not math.isfinite(float(args.reconstruction_weight)) or args.reconstruction_weight < 0:
        raise ValueError("reconstruction-weight must be finite and nonnegative")
    if not math.isfinite(float(args.standard_error_weight)) or args.standard_error_weight < 0:
        raise ValueError("standard-error-weight must be finite and nonnegative")
    if not math.isfinite(float(args.eps)) or args.eps <= 0:
        raise ValueError("eps must be finite and positive")
    if args.action_preview_limit < 0:
        raise ValueError("action-preview-limit must be nonnegative")


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def quantized_modules(anchor: torch.nn.Module, blocks: Sequence[int]) -> dict[str, torch.nn.Module]:
    block_set = {int(block) for block in blocks}
    modules: dict[str, torch.nn.Module] = {}
    for name, module in anchor.named_modules():
        parts = name.split(".")
        if (
            len(parts) >= 4
            and parts[0] == "model"
            and parts[1] == "layers"
            and parts[2].isdigit()
            and int(parts[2]) in block_set
            and all(hasattr(module, attr) for attr in ("qweight", "qzeros", "scales"))
        ):
            modules[name] = module
    found_blocks = {int(name.split(".")[2]) for name in modules}
    missing = sorted(block_set - found_blocks)
    if missing:
        raise ValueError(f"selected blocks do not expose packed quantized modules: {missing}")
    return dict(sorted(modules.items(), key=lambda item: item[0]))


def validate_quant_module(module: torch.nn.Module, *, name: str, bits: int, group_size: int) -> None:
    module_bits = int(getattr(module, "bits", bits))
    module_group_size = int(getattr(module, "group_size", group_size))
    if module_bits != bits or module_group_size != group_size:
        raise ValueError(f"{name} is not W{bits}/G{group_size}")
    if hasattr(module, "g_idx"):
        expected = torch.arange(module.infeatures, device=module.g_idx.device) // group_size
        if not torch.equal(module.g_idx.long(), expected):
            raise ValueError(f"{name} has unsupported non-contiguous g_idx")


def unpack_anchor_zero_grid(module: torch.nn.Module) -> torch.Tensor:
    backend = type(module).__module__
    if backend not in (
        "auto_round_extension.torch.qlinear_torch_zp",
        "auto_round_extension.torch.qlinear_torch",
    ):
        raise ValueError(f"unsupported packed backend {backend}")
    zero_offset = 1 if backend.endswith("qlinear_torch_zp") else 0
    zeros = _unpack_zero_codes(
        module.qzeros.detach().cpu(),
        bits=3,
        out_features=int(module.outfeatures),
    ).t().contiguous()
    groups = int(module.infeatures) // int(module.group_size)
    if zeros.shape != (int(module.outfeatures), groups):
        raise ValueError(
            f"qzeros shape mismatch for {type(module).__name__}: "
            f"{tuple(zeros.shape)} vs {(int(module.outfeatures), groups)}"
        )
    return zeros + zero_offset


def score_single_module_fold(
    *,
    source: torch.nn.Module,
    name: str,
    module: torch.nn.Module,
    original_qweight: torch.Tensor,
    weight_gradient: torch.Tensor,
    input_energy: torch.Tensor,
    fold: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    validate_quant_module(module, name=name, bits=args.bits, group_size=args.group_size)
    source_module = source.get_submodule(name)
    if not hasattr(source_module, "weight"):
        raise ValueError(f"source module {name} does not expose a dense weight")

    codes = unpack_weight_codes(original_qweight)
    if codes.shape != (int(module.outfeatures), int(module.infeatures)):
        raise ValueError(f"decoded qweight shape mismatch for {name}: {tuple(codes.shape)}")
    if not torch.equal(pack_weight_codes(codes), original_qweight):
        raise RuntimeError(f"zero-edit packed qweight roundtrip failed for {name}")

    zeros = unpack_anchor_zero_grid(module)
    scales = module.scales.detach().cpu()
    expected_groups = int(module.infeatures) // int(module.group_size)
    if scales.shape not in (
        (int(module.outfeatures), expected_groups),
        (expected_groups, int(module.outfeatures)),
    ):
        raise ValueError(f"scales shape mismatch for {name}: {tuple(scales.shape)}")

    fp_weight = source_module.weight.detach().cpu()
    if fp_weight.shape != codes.shape:
        raise ValueError(
            f"source/anchor weight shape mismatch for {name}: "
            f"{tuple(fp_weight.shape)} vs {tuple(codes.shape)}"
        )
    if weight_gradient.shape != codes.shape:
        raise ValueError(f"captured gradient shape mismatch for {name}")
    if input_energy.shape != (codes.shape[1],):
        raise ValueError(f"captured input-energy shape mismatch for {name}")

    budget = max(1, math.floor(codes.numel() * float(args.code_fraction)))
    summary = legal_signed_code_pressure(
        codes,
        scales,
        fp_weight,
        weight_gradient,
        input_energy,
        zeros=zeros,
        group_size=int(module.group_size),
        budget=budget,
        reconstruction_weight=float(args.reconstruction_weight),
        standard_error_weight=float(args.standard_error_weight),
        eps=float(args.eps),
    )
    row = {
        "fold": int(fold),
        "module": name,
        "block": int(name.split(".")[2]),
        "local_name": ".".join(name.split(".")[3:]),
        "code_budget": budget,
        "codes_shape": list(codes.shape),
        "scales_shape": list(scales.shape),
        "qzeros_shape": list(module.qzeros.shape),
        "zero_offset_rule": type(module).__module__,
        "summary": summary_to_json(
            summary,
            action_preview_limit=int(args.action_preview_limit),
        ),
    }
    del codes, zeros, scales, fp_weight, summary
    return row


def capture_and_score_foldwise(
    *,
    anchor: torch.nn.Module,
    source: torch.nn.Module,
    modules: Mapping[str, torch.nn.Module],
    originals: Mapping[str, torch.Tensor],
    train_segments: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, list[dict[str, Any]]], list[float], float]:
    rows_by_module: dict[str, list[dict[str, Any]]] = {name: [] for name in modules}
    nlls: list[float] = []
    handles = []
    current_fold = -1
    hook_scoring_seconds = 0.0

    def hook_for(name: str):
        def hook(_module: torch.nn.Module, inputs: tuple[Any, ...], output: torch.Tensor):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"{name} quantized module output must be a tensor")
            if not output.requires_grad:
                output.requires_grad_(True)

            def backward(gradient: torch.Tensor) -> torch.Tensor:
                nonlocal hook_scoring_seconds
                grad = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                weight_gradient = (grad.t() @ x).cpu()
                input_energy = x.square().mean(dim=0).cpu()
                scoring_started = time.perf_counter()
                rows_by_module[name].append(
                    score_single_module_fold(
                        source=source,
                        name=name,
                        module=modules[name],
                        original_qweight=originals[name],
                        weight_gradient=weight_gradient,
                        input_energy=input_energy,
                        fold=current_fold,
                        args=args,
                    )
                )
                hook_scoring_seconds += time.perf_counter() - scoring_started
                del weight_gradient, input_energy
                return gradient

            output.register_hook(backward)

        return hook

    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook_for(name)))
        for fold in range(int(train_segments.shape[0])):
            current_fold = fold
            before_counts = {name: len(rows) for name, rows in rows_by_module.items()}
            anchor.zero_grad(set_to_none=True)
            input_ids = train_segments[fold : fold + 1].to(device)
            logits = anchor(input_ids=input_ids, use_cache=False).logits
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                input_ids[:, 1:].reshape(-1),
            )
            nlls.append(float(loss.detach().cpu()))
            loss.backward()
            missing = sorted(
                name for name, rows in rows_by_module.items() if len(rows) == before_counts[name]
            )
            if missing:
                raise RuntimeError(f"no train-fold statistics captured for modules: {missing[:5]}")
            del input_ids, logits, loss
            anchor.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        for handle in handles:
            handle.remove()
    return rows_by_module, nlls, hook_scoring_seconds


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    visible = require_exactly_one_visible_gpu()
    torch.manual_seed(FIXED_REPRODUCIBILITY_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(FIXED_REPRODUCIBILITY_SEED)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True)
    started = time.perf_counter()
    timing: dict[str, float] = {}
    device = torch.device("cuda:0")
    dtype = dtype_from_name(args.dtype)

    protocol: dict[str, Any] = {
        "method": METHOD,
        "selection_stage": "train_fold_prescreen_only",
        "source": args.source,
        "anchor": str(Path(args.anchor).resolve()),
        "bits": args.bits,
        "group_size": args.group_size,
        "segments": args.segments,
        "seqlen": args.seqlen,
        "selected_count": args.selected_count,
        "code_fraction": args.code_fraction,
        "module_code_budget_rule": "max(1, floor(module_codes * code_fraction))",
        "module_fold_memory_rule": (
            "streaming compact summaries only; dense qlinear gradients are scored inside "
            "the backward hook and not retained across modules/folds"
        ),
        "module_aggregation_rule": (
            "mean(selected_joint_gain across train folds) minus unbiased SE, normalized "
            "by mean selected response energy"
        ),
        "block_aggregation_rule": (
            "sum(aggregated module lower bounds) / sqrt(sum(aggregated module response energy)+eps)"
        ),
        "train_dataset": {
            "name": args.task_dataset,
            "config": args.task_config,
            "split": args.task_split,
            "logical_segments": list(range(args.segments)),
        },
        "forbidden_inputs": {
            "screen_segments": None,
            "heldout_segments": None,
            "test_segments": None,
            "suffix_replay": False,
            "candidate_checkpoint": False,
            "wrapper_block_v2": False,
            "quantizer_vjp": False,
        },
        "gate0_preparation_seconds_target": GATE0_PREP_SECONDS_TARGET,
        "physical_gpu": visible,
        "selection_frozen_before_heldout": True,
        "source_sha256": {
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("code_pressure_prior.py"),
                Path(__file__).with_name("anchor_code_repair.py"),
            )
        },
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    data_started = time.perf_counter()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.source, trust_remote_code=args.trust_remote_code)
    train_segments = _load_wikitext_segments(tokenizer, args)
    timing["data_preparation_seconds"] = time.perf_counter() - data_started
    protocol["train_segments_sha256"] = [sha256_tensor(train_segments[i : i + 1]) for i in range(args.segments)]
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    load_started = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    ).eval()
    anchor, _wrapper = load_checkpoint(
        args.anchor,
        loader=args.loader,
        dtype=dtype,
        device=device,
        gptq_backend=args.gptq_backend,
    )
    anchor.eval()
    if hasattr(anchor.config, "use_cache"):
        anchor.config.use_cache = False
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    depth = len(_decoder_layers(anchor))
    if len(_decoder_layers(source)) != depth:
        raise ValueError("source and anchor decoder depths differ")
    block_indices = _parse_block_indices(args.blocks, depth)
    if args.selected_count > len(block_indices):
        raise ValueError("selected count exceeds probed block count")
    modules = quantized_modules(anchor, block_indices)
    originals = {name: module.qweight.detach().cpu().clone() for name, module in modules.items()}
    timing["model_load_seconds"] = time.perf_counter() - load_started

    torch.cuda.reset_peak_memory_stats()
    gradient_started = time.perf_counter()
    rows_by_module, train_nlls, hook_scoring_seconds = capture_and_score_foldwise(
        anchor=anchor,
        source=source,
        modules=modules,
        originals=originals,
        train_segments=train_segments,
        args=args,
        device=device,
    )
    timing["gradient_capture_seconds"] = time.perf_counter() - gradient_started
    timing["hook_scoring_seconds"] = hook_scoring_seconds

    scoring_started = time.perf_counter()
    module_rows = [
        aggregate_module_folds(
            rows_by_module[name],
            standard_error_weight=float(args.standard_error_weight),
            eps=float(args.eps),
        )
        for name in modules
    ]
    timing["scoring_seconds"] = time.perf_counter() - scoring_started

    by_block: dict[int, list[dict[str, Any]]] = {block: [] for block in block_indices}
    for row in module_rows:
        by_block[int(row["block"])].append(row)
    block_rows = [aggregate_block_modules(by_block[block], eps=float(args.eps)) for block in block_indices]
    ranked = sorted(block_rows, key=lambda row: (-float(row["block_stable_score"]), int(row["block"])))
    top_k = [int(row["block"]) for row in ranked[: args.selected_count]]
    positives = parse_historical_positive_blocks(args.historical_positive_blocks_json)

    elapsed = time.perf_counter() - started
    timing["total_preparation_seconds"] = elapsed
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    result: dict[str, Any] = {
        "method": METHOD,
        "protocol_path": str((args.output_dir / "protocol.json").resolve()),
        "selection_frozen_before_heldout": True,
        "candidate_input": None,
        "materialized_candidate_model": None,
        "screen_or_heldout_input": None,
        "configuration": {
            "source": args.source,
            "anchor": str(Path(args.anchor).resolve()),
            "bits": args.bits,
            "group_size": args.group_size,
            "segments": args.segments,
            "seqlen": args.seqlen,
            "probed_blocks": block_indices,
            "selected_count": args.selected_count,
            "code_fraction": args.code_fraction,
            "module_count": len(modules),
            "stat_cache_mode": "streaming_hook_compact",
        },
        "train_only_measurements": {
            "train_nlls": train_nlls,
            "train_segments_sha256": protocol["train_segments_sha256"],
        },
        "ranked_blocks": [
            {
                key: value
                for key, value in row.items()
                if key != "modules"
            }
            for row in ranked
        ],
        "block_details": ranked,
        "top_k_blocks": top_k,
        "historical_positive_blocks": positives,
        "topk_recall_manifest": topk_overlap_report([int(row["block"]) for row in ranked], positives),
        "cost_gate": {
            "target_total_preparation_seconds": GATE0_PREP_SECONDS_TARGET,
            "total_preparation_seconds": elapsed,
            "passed_preparation_target": elapsed <= GATE0_PREP_SECONDS_TARGET,
            "note": "Recall is reported against optional historical positives only; no held-out quality is read.",
        },
        "timing": timing,
        "cuda": {
            "visible_physical_gpu": visible,
            "device_name": torch.cuda.get_device_name(0),
            "peak_allocated_bytes": int(peak_allocated),
            "peak_reserved_bytes": int(peak_reserved),
        },
        "audit": {
            "wrapper_block_v2_used": False,
            "quantizer_vjp_used": False,
            "candidate_checkpoint_written": False,
            "suffix_counterfactual_replay_used": False,
            "screen_or_test_quality_read": False,
            "deployable_candidate_training_steps": 0,
            "selection_inputs": ["train_fold_anchor_gradients", "source_fp_weights", "anchor_packed_w3_codes"],
            "dense_gradient_cache_retained": False,
        },
    }
    (args.output_dir / "probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "method": METHOD,
                "output": str((args.output_dir / "probe.json").resolve()),
                "top_k_blocks": top_k,
                "total_preparation_seconds": elapsed,
                "passed_preparation_target": elapsed <= GATE0_PREP_SECONDS_TARGET,
                "visible_gpu": visible,
                "peak_cuda_allocated_gb": peak_allocated / 1e9,
            },
            indent=2,
        )
    )
    del source, anchor, rows_by_module, train_segments
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main(argv: Sequence[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
