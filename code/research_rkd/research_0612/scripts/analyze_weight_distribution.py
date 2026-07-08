#!/usr/bin/env python3
"""Analyze per-layer weight distribution statistics for adaptive loss weighting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import numpy as np

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
for p in (str(WORKSPACE_ROOT), str(LEGACY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_utils import enable_transformers_source, load_tokenizer_and_model

TRANSFORMERS_SRC = WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main"
enable_transformers_source(str(TRANSFORMERS_SRC))


def compute_layer_stats(model, last_block_name="model.layers.35"):
    """Compute weight distribution statistics for each transformer block."""
    stats = {}
    for name, param in model.named_parameters():
        if "layers." not in name or "weight" not in name:
            continue
        parts = name.split(".")
        layer_idx = None
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts):
                try:
                    layer_idx = int(parts[i + 1])
                    break
                except ValueError:
                    continue
        if layer_idx is None:
            continue

        layer_key = f"model.layers.{layer_idx}"
        if layer_key not in stats:
            stats[layer_key] = {"weights": [], "layer_idx": layer_idx}
        stats[layer_key]["weights"].append(param.data.flatten().float().cpu())

    results = {}
    for layer_key, info in sorted(stats.items(), key=lambda x: x[1]["layer_idx"]):
        all_w = torch.cat(info["weights"])
        w_np = all_w.numpy()

        mu = w_np.mean()
        sigma = w_np.std()
        kurtosis = float(((w_np - mu) ** 4).mean() / (sigma ** 4 + 1e-12))
        outlier_ratio = float((np.abs(w_np) > 3 * sigma).mean())
        dynamic_range = float(np.abs(w_np).max() / (np.median(np.abs(w_np)) + 1e-12))
        skewness = float(((w_np - mu) ** 3).mean() / (sigma ** 3 + 1e-12))

        results[layer_key] = {
            "layer_idx": info["layer_idx"],
            "kurtosis": kurtosis,
            "outlier_ratio": outlier_ratio,
            "dynamic_range": dynamic_range,
            "skewness": skewness,
            "std": float(sigma),
            "num_params": len(w_np),
        }

    return results


def compute_adaptive_weights(stats, beta=0.5):
    """Compute LALW adaptive weights from layer statistics."""
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    kurtoses = np.array([stats[k]["kurtosis"] for k in layers])
    outlier_ratios = np.array([stats[k]["outlier_ratio"] for k in layers])

    kappa_mean = kurtoses.mean()
    r_mean = outlier_ratios.mean() + 1e-12

    difficulty_scores = (kurtoses / kappa_mean) * (1 + beta * outlier_ratios / r_mean)
    d_mean = difficulty_scores.mean()
    alpha_weights = difficulty_scores / d_mean

    result = {}
    for i, layer_key in enumerate(layers):
        result[layer_key] = {
            "difficulty_score": float(difficulty_scores[i]),
            "alpha_weight": float(alpha_weights[i]),
            "kurtosis": float(kurtoses[i]),
            "outlier_ratio": float(outlier_ratios[i]),
        }
    return result


def compute_loss_selection(stats, kappa_thresh=None, percentile=None):
    """ALS: select loss function per layer based on kurtosis.

    Args:
        stats: layer statistics dict
        kappa_thresh: explicit threshold value. If None and percentile is None, uses median.
        percentile: float in (0, 1). If set, uses that percentile as threshold.
                    e.g. percentile=0.33 means 33rd percentile.
    """
    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    kurtoses = [stats[k]["kurtosis"] for k in layers]

    if percentile is not None:
        kappa_thresh = float(np.percentile(kurtoses, percentile * 100))
    elif kappa_thresh is None:
        kappa_thresh = float(np.median(kurtoses))

    selection = {}
    for layer_key in layers:
        k = stats[layer_key]["kurtosis"]
        selection[layer_key] = {
            "loss_type": "huber" if k > kappa_thresh else "mse",
            "kurtosis": k,
            "threshold": kappa_thresh,
        }
    return selection, kappa_thresh


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data01/datasets/Qwen3-8B")
    parser.add_argument("--output", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--beta", type=float, default=0.5)
    args = parser.parse_args()

    output_dir = Path(args.output) if args.output else Path(__file__).resolve().parents[1] / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model}...")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=args.device, trust_remote_code=True
    )

    print("Computing layer statistics...")
    stats = compute_layer_stats(model)

    print("Computing adaptive weights (LALW)...")
    weights = compute_adaptive_weights(stats, beta=args.beta)

    print("Computing loss selection (ALS)...")
    selection, thresh = compute_loss_selection(stats)

    output = {
        "model": args.model,
        "layer_stats": stats,
        "lalw_weights": weights,
        "als_selection": selection,
        "als_threshold": thresh,
        "config": {"beta": args.beta},
    }

    out_path = output_dir / "weight_distribution_analysis.json"
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved to {out_path}")

    print("\n=== Summary ===")
    print(f"Total layers: {len(stats)}")
    kurtoses = [stats[k]['kurtosis'] for k in sorted(stats.keys())]
    print(f"Kurtosis range: {min(kurtoses):.2f} - {max(kurtoses):.2f} (median={np.median(kurtoses):.2f})")
    alphas = [weights[k]['alpha_weight'] for k in sorted(weights.keys())]
    print(f"LALW weight range: {min(alphas):.3f} - {max(alphas):.3f}")
    huber_count = sum(1 for k in selection if selection[k]['loss_type'] == 'huber')
    print(f"ALS: {huber_count} layers use Huber, {len(selection)-huber_count} use MSE (thresh={thresh:.2f})")


if __name__ == "__main__":
    main()
