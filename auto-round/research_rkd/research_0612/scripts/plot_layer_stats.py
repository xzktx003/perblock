#!/usr/bin/env python3
"""Plot weight distribution statistics: kurtosis & LALW weights per layer (research_0612)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def plot_layer_stats():
    analysis_path = ROOT / "results" / "weight_distribution_analysis.json"
    data = json.loads(analysis_path.read_text())

    stats = data["layer_stats"]
    weights = data["lalw_weights"]
    als = data["als_selection"]

    layers = sorted(stats.keys(), key=lambda k: stats[k]["layer_idx"])
    indices = [stats[k]["layer_idx"] for k in layers]
    kurtoses = [stats[k]["kurtosis"] for k in layers]
    alphas = [weights[k]["alpha_weight"] for k in layers]
    loss_types = [als[k]["loss_type"] for k in layers]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Panel 1: Kurtosis per layer (log scale)
    ax = axes[0]
    colors = ["#e74c3c" if lt == "huber" else "#3498db" for lt in loss_types]
    ax.bar(indices, kurtoses, color=colors, alpha=0.8, edgecolor="none")
    ax.set_yscale("log")
    ax.set_ylabel("Kurtosis (log)")
    ax.set_title("Per-Layer Weight Kurtosis (Red=Huber selected, Blue=MSE selected)")
    ax.axhline(data["als_threshold"], color="black", linestyle="--", alpha=0.5,
               label=f"ALS threshold={data['als_threshold']:.1f}")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: LALW adaptive weight
    ax = axes[1]
    ax.bar(indices, alphas, color="#27ae60", alpha=0.8, edgecolor="none")
    ax.axhline(1.0, color="black", linestyle="--", alpha=0.5, label="uniform weight (1.0)")
    ax.set_ylabel("LALW α weight")
    ax.set_title("Layer-Adaptive Loss Weight (LALW)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: Outlier ratio
    outliers = [stats[k]["outlier_ratio"] * 100 for k in layers]
    ax = axes[2]
    ax.bar(indices, outliers, color="#8e44ad", alpha=0.8, edgecolor="none")
    ax.set_ylabel("Outlier ratio (%)")
    ax.set_xlabel("Layer index")
    ax.set_title("Weight Outlier Ratio (|w| > 3σ)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = FIG / "layer_weight_stats.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    plot_layer_stats()
