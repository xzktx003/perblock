#!/usr/bin/env python3
"""Estimate diagonal output-Fisher propagation prices for Transformer blocks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from auto_round.calib_dataset import get_dataloader  # noqa: E402
from auto_round.utils.model import get_block_names, get_module  # noqa: E402
from propagation_loss import normalize_channel_price  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--positions-per-sample", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--min-price-ratio", type=float, default=0.05)
    parser.add_argument("--max-price-ratio", type=float, default=20.0)
    parser.add_argument(
        "--curvature-rank",
        type=int,
        default=0,
        help="Rank of the optional cross-channel Fisher factor; zero disables it.",
    )
    parser.add_argument(
        "--sketch-rows-per-sample",
        type=int,
        default=32,
        help="Valid hidden-gradient rows retained per calibration sample for the low-rank sketch.",
    )
    parser.add_argument(
        "--save-adjoint",
        action="store_true",
        help="Store sample- and token-aligned trajectory adjoints for quantizer optimization.",
    )
    parser.add_argument(
        "--adjoint-normalization",
        choices=("global", "per_sample"),
        default="global",
        help="Global preserves layer/sample Fisher strength; per_sample is a diagnostic ablation.",
    )
    return parser.parse_args()


def _hidden_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"unsupported block output type: {type(output)!r}")


def _select_positions(mask: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
    valid = torch.nonzero(mask.reshape(-1).bool(), as_tuple=False).flatten()
    if valid.numel() == 0:
        return valid
    count = min(count, valid.numel())
    order = torch.randperm(valid.numel(), generator=generator, device="cpu")[:count]
    return valid.cpu()[order].to(mask.device)


def main() -> None:
    args = parse_args()
    if args.positions_per_sample <= 0:
        raise ValueError("positions-per-sample must be positive")
    if args.temperature <= 0:
        raise ValueError("temperature must be positive")
    if args.curvature_rank < 0:
        raise ValueError("curvature-rank must be non-negative")
    if args.sketch_rows_per_sample <= 0:
        raise ValueError("sketch-rows-per-sample must be positive")
    if args.save_adjoint and args.batch_size != 1:
        raise ValueError("save-adjoint currently requires batch-size=1 for exact sample alignment")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    block_groups = get_block_names(model)
    if not block_groups:
        raise RuntimeError("could not discover Transformer blocks")
    block_names = block_groups[-1]

    activations: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            hidden = _hidden_tensor(output)
            if not hidden.requires_grad:
                hidden.requires_grad_(True)
            hidden.retain_grad()
            activations[name] = hidden

        return hook

    for name in block_names:
        handles.append(get_module(model, name).register_forward_hook(make_hook(name)))

    channel_sums: dict[str, torch.Tensor] = {}
    channel_counts: dict[str, int] = {}
    curvature_rows: dict[str, list[torch.Tensor]] = {}
    adjoint_rows: dict[str, list[torch.Tensor]] = {}
    adjoint_positions: list[torch.Tensor] = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    sample_generator = torch.Generator(device=device)
    sample_generator.manual_seed(args.seed + 1)

    dataloader = get_dataloader(
        tokenizer,
        args.seqlen,
        args.dataset,
        seed=args.seed,
        bs=args.batch_size,
        nsamples=args.nsamples,
    )

    processed = 0
    try:
        for batch in dataloader:
            if batch is None:
                continue
            activations.clear()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits.float() / args.temperature

            flat_mask = attention_mask.reshape(-1)
            position_count = args.positions_per_sample * input_ids.shape[0]
            positions = _select_positions(flat_mask, position_count, generator)
            if positions.numel() == 0:
                continue
            if args.save_adjoint:
                if positions.numel() != args.positions_per_sample:
                    raise RuntimeError(
                        "save-adjoint requires every sample to provide positions-per-sample valid tokens"
                    )
                adjoint_positions.append(positions.detach().cpu())
            flat_logits = logits.reshape(-1, logits.shape[-1])[positions]
            probs = torch.softmax(flat_logits.detach(), dim=-1)
            sampled = torch.multinomial(probs, num_samples=1, generator=sample_generator).squeeze(-1)
            selected_logp = torch.log_softmax(flat_logits, dim=-1).gather(1, sampled[:, None]).squeeze(1)
            signs = torch.randint(0, 2, selected_logp.shape, generator=generator, device="cpu")
            signs = signs.to(device=device, dtype=selected_logp.dtype).mul_(2).sub_(1)
            fisher_probe = (selected_logp * signs).sum() / math.sqrt(selected_logp.numel())
            fisher_probe.backward()

            sketch_positions = _select_positions(
                flat_mask,
                args.sketch_rows_per_sample * input_ids.shape[0],
                generator,
            )

            for name, hidden in activations.items():
                grad = hidden.grad
                if grad is None:
                    raise RuntimeError(f"no propagation gradient captured for {name}")
                squared = grad.detach().float().square()
                channel_sums[name] = channel_sums.get(name, 0) + squared.sum(dim=tuple(range(squared.ndim - 1))).cpu()
                channel_counts[name] = channel_counts.get(name, 0) + math.prod(squared.shape[:-1])
                if args.curvature_rank > 0:
                    selected_rows = grad.detach().float().reshape(-1, grad.shape[-1])[sketch_positions]
                    curvature_rows.setdefault(name, []).append(selected_rows.cpu())
                if args.save_adjoint:
                    aligned = grad.detach().float().reshape(-1, grad.shape[-1])[positions]
                    adjoint_rows.setdefault(name, []).append(aligned.cpu())
            processed += input_ids.shape[0]
            if processed >= args.nsamples:
                break
    finally:
        for handle in handles:
            handle.remove()

    if not channel_sums:
        raise RuntimeError("no Fisher prices were collected")

    raw_prices = {
        name: channel_sums[name] / max(channel_counts[name], 1)
        for name in channel_sums
    }
    normalized_prices = {
        name: normalize_channel_price(
            raw,
            min_ratio=args.min_price_ratio,
            max_ratio=args.max_price_ratio,
        ).cpu()
        for name, raw in raw_prices.items()
    }
    layer_mass = {name: float(raw.mean()) for name, raw in raw_prices.items()}
    curvature_factors: dict[str, torch.Tensor] = {}
    curvature_explained: dict[str, float] = {}
    if args.curvature_rank > 0:
        for layer_index, name in enumerate(block_names):
            rows = torch.cat(curvature_rows.get(name, []), dim=0)
            if rows.numel() == 0:
                raise RuntimeError(f"no curvature sketch rows were collected for {name}")
            rank = min(args.curvature_rank, min(rows.shape))
            torch.manual_seed(args.seed + 1000 + layer_index)
            _, singular_values, right_vectors = torch.svd_lowrank(
                rows,
                q=rank,
                niter=2,
            )
            factor = singular_values[:, None] * right_vectors.transpose(0, 1)
            factor = factor / math.sqrt(rows.shape[0])
            mean_diagonal = factor.square().sum(dim=0).mean().clamp_min(1e-12)
            curvature_factors[name] = (factor / mean_diagonal.sqrt()).cpu()
            curvature_explained[name] = float(
                singular_values.square().sum() / rows.square().sum().clamp_min(1e-12)
            )
    trajectory_adjoints: dict[str, torch.Tensor] = {}
    adjoint_layer_rms: dict[str, float] = {}
    stacked_adjoint_positions = None
    if args.save_adjoint:
        stacked_adjoint_positions = torch.stack(adjoint_positions, dim=0)
        raw_adjoint_factors: dict[str, torch.Tensor] = {}
        for name in block_names:
            factors = torch.stack(adjoint_rows.get(name, []), dim=0).float()
            if factors.shape[:2] != stacked_adjoint_positions.shape:
                raise RuntimeError(
                    f"adjoint alignment failed for {name}: {factors.shape} vs "
                    f"{stacked_adjoint_positions.shape}"
                )
            raw_adjoint_factors[name] = factors
            adjoint_layer_rms[name] = float(factors.square().mean().sqrt())
        if args.adjoint_normalization == "global":
            global_rms = torch.stack(
                [value.square().mean() for value in raw_adjoint_factors.values()]
            ).mean().sqrt()
            if global_rms <= 1e-12:
                raise RuntimeError("zero-energy global trajectory adjoint")
            for name, factors in raw_adjoint_factors.items():
                trajectory_adjoints[name] = (factors / global_rms).to(torch.float16)
        else:
            for name, factors in raw_adjoint_factors.items():
                rms = factors.square().mean(dim=(1, 2), keepdim=True).sqrt()
                if torch.any(rms <= 1e-12):
                    raise RuntimeError(f"zero-energy trajectory adjoint for {name}")
                trajectory_adjoints[name] = (factors / rms).to(torch.float16)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "format_version": 2,
        "method": "monte_carlo_predictive_fisher_diagonal_lowrank",
        "prices": normalized_prices,
        "raw_prices": {name: value.cpu() for name, value in raw_prices.items()},
        "layer_mass": layer_mass,
        "curvature_factors": curvature_factors,
        "curvature_explained": curvature_explained,
        "adjoint_positions": stacked_adjoint_positions,
        "trajectory_adjoints": trajectory_adjoints,
        "adjoint_layer_rms": adjoint_layer_rms,
        "metadata": {
            "model": args.model,
            "dataset": args.dataset,
            "seqlen": args.seqlen,
            "requested_nsamples": args.nsamples,
            "processed_nsamples": processed,
            "positions_per_sample": args.positions_per_sample,
            "temperature": args.temperature,
            "seed": args.seed,
            "dtype": args.dtype,
            "curvature_rank": args.curvature_rank,
            "sketch_rows_per_sample": args.sketch_rows_per_sample,
            "save_adjoint": args.save_adjoint,
            "adjoint_normalization": args.adjoint_normalization,
            "block_names": block_names,
        },
    }
    torch.save(artifact, output)
    summary = {
        **artifact["metadata"],
        "output": str(output),
        "layers": len(normalized_prices),
        "curvature_rank": args.curvature_rank,
        "mean_curvature_explained": (
            sum(curvature_explained.values()) / len(curvature_explained)
            if curvature_explained
            else None
        ),
        "adjoint_samples": (
            int(stacked_adjoint_positions.shape[0])
            if stacked_adjoint_positions is not None
            else 0
        ),
        "layer_mass_min": min(layer_mass.values()),
        "layer_mass_max": max(layer_mass.values()),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
