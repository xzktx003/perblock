#!/usr/bin/env python3
"""Candidate-free block-interaction router Gate-0.

The runner obtains one source-vs-anchor decoder-block displacement per
calibration segment, one exact anchor NLL cotangent, and a small adaptive bank
of terminal Fisher projections.  It ranks block *sets* with a quadratic
cross-block surrogate before any W3 candidate, parent block, checkpoint,
held-out input, or task score is materialised.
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
from typing import Any

# CUDA reads this setting before the first cuBLAS operation.  Set it before
# importing/initialising the model so deterministic BIR runs fail closed
# instead of silently falling back to nondeterministic GEMMs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F

from research_propagation.block_interaction_router import (
    exact_quadratic_router,
    stable_prefix,
    token_stratified_inner_product,
)
from research_propagation.pre_generation_diagnostic import hidden
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.terminal_fisher_sketch import fisher_cotangent


def _tree_to(value: Any, device: torch.device | str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(_tree_to(item, device) for item in value)
    if isinstance(value, list):
        return [_tree_to(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _tree_to(item, device) for key, item in value.items()}
    return value


def _input_sha256(ids: torch.Tensor) -> str:
    return hashlib.sha256(ids.detach().cpu().numpy().tobytes()).hexdigest()


def normalized_fisher_response(
    delta: torch.Tensor,
    gradient: torch.Tensor,
    *,
    strata: int,
) -> torch.Tensor:
    """Put a Fisher cotangent response back in mean-CE per-token units."""

    grad = gradient.detach().float()
    if grad.ndim < 2:
        raise ValueError("gradient must have at least two dimensions")
    token_count = grad.reshape(-1, grad.shape[-1]).shape[0]
    return token_stratified_inner_product(
        delta, grad, strata=strata
    ) * math.sqrt(token_count)


def _validate_one_gpu() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible GPU is required")
    return visible


def _configure_determinism(seed: int) -> None:
    """Fix CUDA/host arithmetic choices before collecting router features.

    BIR is a ranking gate, so a sub-ULP tie crossing must not silently change
    the selected block set between two identical runs. The seed is part of the
    frozen protocol; this is deterministic execution, not a seed sweep.
    ``allow_tf32`` is disabled because the Fisher Gram objective is assembled
    from small differences of BF16 block responses.
    """

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _capture_displacements_and_linear(
    anchor: torch.nn.Module,
    source: torch.nn.Module,
    ids: torch.Tensor,
    *,
    strata: int,
    device: torch.device,
) -> tuple[float, dict[int, torch.Tensor], list[float], list[float], list[float]]:
    """Run one anchor pass and source-block probes, returning block deltas."""

    depth = len(anchor.model.layers)
    if len(source.model.layers) != depth:
        raise ValueError("source and anchor decoder depths differ")
    deltas: dict[int, torch.Tensor] = {}
    linear = [float("nan")] * depth
    residual_norm = [float("nan")] * depth
    cotangent_norm = [float("nan")] * depth
    handles = []
    anchor.eval()
    source.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    for parameter in source.parameters():
        parameter.requires_grad_(False)

    def hook_for(index: int):
        def hook(_module, args, kwargs, output):
            h = hidden(output)
            if not h.requires_grad:
                h.requires_grad_(True)
            source_block = source.model.layers[index]
            source_block.to(device)
            try:
                with torch.no_grad():
                    source_output = hidden(source_block(*args, **kwargs)).detach().float()
            finally:
                source_block.to("cpu")
            delta = source_output - h.detach().float()
            if delta.shape != h.shape or not torch.isfinite(delta).all():
                raise RuntimeError(f"invalid source displacement at block {index}")
            deltas[index] = delta.detach()
            residual_norm[index] = float(delta.square().mean().sqrt().detach().cpu())

            def backward(gradient):
                grad = gradient.detach().float()
                cotangent_norm[index] = float(grad.square().mean().sqrt().detach().cpu())
                linear[index] = float(
                    token_stratified_inner_product(delta, grad, strata=strata)
                    .detach()
                    .cpu()
                )
                return gradient

            h.register_hook(backward)

        return hook

    try:
        for index, layer in enumerate(anchor.model.layers):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        logits = anchor(input_ids=ids, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.shape[-1]),
            ids[:, 1:].reshape(-1),
        )
        loss.backward()
        if len(deltas) != depth or any(not math.isfinite(value) for value in linear):
            raise RuntimeError("incomplete block displacement/cotangent capture")
        return float(loss.detach().cpu()), deltas, linear, residual_norm, cotangent_norm
    finally:
        for handle in handles:
            handle.remove()
        anchor.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def _capture_fisher_feature(
    anchor: torch.nn.Module,
    ids: torch.Tensor,
    deltas: dict[int, torch.Tensor],
    *,
    strata: int,
    generator_seed: int,
    device: torch.device,
) -> list[float]:
    """Capture one fixed Fisher projection's block-response feature row."""

    depth = len(anchor.model.layers)
    values = [float("nan")] * depth
    handles = []
    generator = torch.Generator(device=device)
    generator.manual_seed(int(generator_seed))
    anchor.eval()
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)

    def hook_for(index: int):
        def hook(_module, _args, _kwargs, output):
            h = hidden(output)
            if not h.requires_grad:
                h.requires_grad_(True)

            def backward(gradient):
                # fisher_cotangent is normalized by 1/sqrt(T).  The helper
                # restores mean-CE per-token units before the quadratic router
                # combines projection rows.
                response = normalized_fisher_response(
                    deltas[index], gradient, strata=strata
                )
                values[index] = float(response.detach().cpu())
                return gradient

            h.register_hook(backward)

        return hook

    try:
        for index, layer in enumerate(anchor.model.layers):
            handles.append(layer.register_forward_hook(hook_for(index), with_kwargs=True))
        logits = anchor(input_ids=ids, use_cache=False).logits
        usable = logits[:, :-1].float().reshape(-1, logits.shape[-1])
        probabilities = usable.softmax(dim=-1)
        noise = torch.randn(
            probabilities.shape,
            generator=generator,
            device=device,
            dtype=probabilities.dtype,
        )
        cotangent = fisher_cotangent(probabilities, noise)
        scalar = (usable * cotangent).sum()
        scalar.backward()
        if any(not math.isfinite(value) for value in values):
            raise RuntimeError("incomplete Fisher block-response capture")
        return values
    finally:
        for handle in handles:
            handle.remove()
        anchor.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def run_probe(args: argparse.Namespace) -> dict:
    visible = _validate_one_gpu()
    _configure_determinism(args.hash_seed)
    if args.segments < 1 or args.seqlen < 2 or args.projections < 1:
        raise ValueError("segments, seqlen, and projections must be positive")
    if args.min_projections < 1 or args.min_projections > args.projections:
        raise ValueError("min_projections must be in [1, projections]")
    if args.budget < 1:
        raise ValueError("budget must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.perf_counter()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    data = load_dataset("wikitext", args.task_config, split=args.task_split)
    ids = tokenizer(
        "\n\n".join(data["text"]), return_tensors="pt", add_special_tokens=False
    ).input_ids

    model_start = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).eval()
    anchor, _ = load_checkpoint(
        args.anchor,
        loader="transformers",
        dtype=torch.bfloat16,
        device=device,
        gptq_backend="torch",
    )
    model_load_seconds = time.perf_counter() - model_start
    source.model.layers = torch.nn.ModuleList(source.model.layers)
    depth = len(anchor.model.layers)
    if len(source.model.layers) != depth:
        raise ValueError("source and anchor depth mismatch")
    torch.cuda.reset_peak_memory_stats()

    fold_rows = []
    all_features: list[list[float]] = []
    linear_rows = []
    residual_rows = []
    cotangent_rows = []
    projection_selections: list[list[int]] = []
    stopped_after = 0
    for segment_index in range(args.segments):
        segment = ids[:, segment_index * args.seqlen : (segment_index + 1) * args.seqlen]
        if segment.shape[1] != args.seqlen:
            raise ValueError("insufficient train calibration tokens")
        segment = segment.to(device)
        segment_start = time.perf_counter()
        anchor_loss, deltas, linear, residual_norm, cotangent_norm = (
            _capture_displacements_and_linear(
                anchor,
                source,
                segment,
                strata=args.strata,
                device=device,
            )
        )
        features = []
        local_selections = []
        for projection_index in range(args.projections):
            row = _capture_fisher_feature(
                anchor,
                segment,
                deltas,
                strata=args.strata,
                generator_seed=args.hash_seed + 1009 * (segment_index + 1) + projection_index,
                device=device,
            )
            features.append(row)
            current = exact_quadratic_router(
                linear,
                features,
                budget=args.budget,
                curvature_weight=args.curvature_weight,
            )
            local_selections.append(list(current.blocks))
            projection_selections.append(list(current.blocks))
            stable = stable_prefix(
                local_selections,
                min_projections=args.min_projections,
                required_jaccard=args.required_jaccard,
                required_rounds=args.required_rounds,
            )
            if stable is not None:
                stopped_after = max(stopped_after, stable)
                break
        if not features:
            raise RuntimeError("no Fisher projection was captured")
        all_features.extend(features)
        linear_rows.append(linear)
        residual_rows.append(residual_norm)
        cotangent_rows.append(cotangent_norm)
        fold_rows.append(
            {
                "segment": segment_index,
                "input_sha256": _input_sha256(segment),
                "anchor_nll": anchor_loss,
                "projections_used": len(features),
                "selection_after_last_projection": local_selections[-1],
                "elapsed_seconds": time.perf_counter() - segment_start,
                "linear": linear,
                "residual_norm": residual_norm,
                "cotangent_norm": cotangent_norm,
            }
        )
        del segment, deltas
        gc.collect()

    linear_mean = torch.tensor(linear_rows, dtype=torch.float64).mean(dim=0).tolist()
    feature_array = all_features
    final = exact_quadratic_router(
        linear_mean,
        feature_array,
        budget=args.budget,
        curvature_weight=args.curvature_weight,
    )
    residual_mean = torch.tensor(residual_rows, dtype=torch.float64).mean(dim=0).tolist()
    cotangent_mean = torch.tensor(cotangent_rows, dtype=torch.float64).mean(dim=0).tolist()
    signed_order = sorted(range(depth), key=lambda i: (linear_mean[i], i))[: args.budget]
    local_order = sorted(range(depth), key=lambda i: (residual_mean[i], i))[: args.budget]
    upper_order = sorted(
        range(depth),
        key=lambda i: (-residual_mean[i] * cotangent_mean[i], i),
    )[: args.budget]
    historical = []
    if args.historical_positive_file:
        historical_payload = json.loads(Path(args.historical_positive_file).read_text())
        if isinstance(historical_payload, dict):
            historical = historical_payload.get("historical_positive_blocks", [])
        else:
            historical = historical_payload
    historical = sorted(int(x) for x in historical)

    def recall(blocks: list[int]) -> dict:
        hits = sorted(set(blocks) & set(historical))
        return {
            "topk": list(blocks),
            "hits": hits,
            "recall": len(hits) / len(historical) if historical else None,
        }

    elapsed = time.perf_counter() - started
    result = {
        "method": "RAUBA-BIR-block-interaction-router-gate0",
        "status": "ok",
        "source": args.source,
        "anchor": args.anchor,
        "dataset": f"wikitext:{args.task_config}:{args.task_split}",
        "seqlen": args.seqlen,
        "segments": args.segments,
        "budget": args.budget,
        "strata": args.strata,
        "max_projections": args.projections,
        "min_projections": args.min_projections,
        "curvature_weight": args.curvature_weight,
        "hash_seed": args.hash_seed,
        "required_jaccard": args.required_jaccard,
        "required_rounds": args.required_rounds,
        "model_load_seconds": model_load_seconds,
        "elapsed_seconds": elapsed,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / (1024**3),
        "visible_gpu": visible,
        "linear_mean": linear_mean,
        "residual_norm_mean": residual_mean,
        "cotangent_norm_mean": cotangent_mean,
        "fisher_features": feature_array,
        "fold_rows": fold_rows,
        "projection_selections": projection_selections,
        "adaptive_stopped_after": stopped_after or args.projections,
        "selected_blocks": list(final.blocks),
        "selected_objective": final.objective,
        "selected_linear": final.linear,
        "selected_quadratic": final.quadratic,
        "evaluated_subsets": final.evaluated_subsets,
        "controls": {
            "signed_linear": signed_order,
            "local_error": local_order,
            "riub_proxy": upper_order,
        },
        "historical_positive_recall_posthoc": {
            "historical_positive_blocks": historical,
            "router": recall(list(final.blocks)),
            "signed_linear": recall(signed_order),
            "local_error": recall(local_order),
            "riub_proxy": recall(upper_order),
        },
        "cost_gate": {
            "limit_seconds": args.cost_gate_seconds,
            "elapsed_seconds": elapsed,
            "passed": elapsed <= args.cost_gate_seconds,
        },
        "audit": {
            "candidate_blocks_materialized": False,
            "candidate_checkpoint_written": False,
            "optimizer_updates_executed": 0,
            "heldout_or_test_read": False,
            "c4_read": False,
            "lm_eval_read": False,
            "qlinear_hooks_used": False,
            "block_output_hooks_used": True,
            "selection_frozen_before_heldout": True,
        },
        "protocol": {
            "source": args.source,
            "anchor": args.anchor,
            "effective_average_bits": 5.101838,
            "deterministic_algorithms": True,
            "tf32_allowed": False,
            "code_sha256": {
                name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ("probe_block_interaction_router.py", "block_interaction_router.py")
            },
            "train_segment_sha256": [row["input_sha256"] for row in fold_rows],
            "selection_frozen_before_heldout": True,
        },
        "principle": {
            "displacement": "FP source block evaluated on the deployed anchor input minus anchor block output",
            "linear": "anchor NLL directional derivative, token residual-energy strata equally weighted",
            "curvature": "fixed Fisher terminal projections produce cross-block Gram features",
            "fisher_normalization": "sqrt(token_count) restores per-token units after fisher_cotangent 1/sqrt(T) normalization",
            "routing": "exact CPU fixed-cardinality quadratic optimization over block IDs",
            "early_stop": "stop projection bank when consecutive block sets meet the pre-registered Jaccard rule",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    (args.output.parent / "protocol.json").write_text(
        json.dumps(result["protocol"], indent=2)
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--segments", type=int, default=1)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--strata", type=int, default=4)
    parser.add_argument("--projections", type=int, default=4)
    parser.add_argument("--min-projections", type=int, default=2)
    parser.add_argument("--required-jaccard", type=float, default=1.0)
    parser.add_argument("--required-rounds", type=int, default=2)
    parser.add_argument("--curvature-weight", type=float, default=0.5)
    parser.add_argument("--hash-seed", type=int, default=20260922)
    parser.add_argument("--cost-gate-seconds", type=float, default=120.0)
    parser.add_argument("--task-config", default="wikitext-2-raw-v1")
    parser.add_argument("--task-split", default="train")
    parser.add_argument("--historical-positive-file", type=Path)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_probe(args)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "elapsed_seconds",
                    "selected_blocks",
                    "selected_objective",
                    "adaptive_stopped_after",
                    "historical_positive_recall_posthoc",
                    "cost_gate",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
