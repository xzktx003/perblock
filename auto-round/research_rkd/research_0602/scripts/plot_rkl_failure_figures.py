#!/usr/bin/env python3
"""Figures for Naive-RKL failure analysis (Qwen3-8B, full 10-task eval)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

RESEARCH_ROOT = Path(__file__).resolve().parents[1]

TASKS = [
    "agieval",
    "mmlu",
    "gsm8k",
    "bbh",
    "truthfulqa_mc2",
    "arc_challenge",
    "winogrande",
    "hellaswag",
    "piqa",
    "mathqa",
]

TASK_LABELS = {
    "agieval": "AGIEval",
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
    "bbh": "BBH",
    "truthfulqa_mc2": "TruthfulQA",
    "arc_challenge": "ARC-C",
    "winogrande": "WinoGrande",
    "hellaswag": "HellaSwag",
    "piqa": "PIQA",
    "mathqa": "MathQA",
}

COL_MSE = "#2E86AB"
COL_RKL = "#C73E1D"
COL_FP = "#6C757D"


def plot_rkl_failure(
    fp_scores: dict[str, float],
    mse_scores: dict[str, float],
    rkl_scores: dict[str, float],
    out_dir: Path,
    *,
    model_tag: str = "qwen3_8b",
) -> dict[str, str]:
    """Write PNGs; return markdown-relative paths from research_0602 root."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [TASK_LABELS[t] for t in TASKS]
    x = np.arange(len(TASKS))
    fp_v = [fp_scores[t] for t in TASKS]
    mse_v = [mse_scores[t] for t in TASKS]
    rkl_v = [rkl_scores[t] for t in TASKS]
    delta = [rkl_v[i] - mse_v[i] for i in range(len(TASKS))]
    mse_mean = float(np.mean(mse_v))
    rkl_mean = float(np.mean(rkl_v))
    fp_mean = float(np.mean(fp_v))

    rel_paths: dict[str, str] = {}

    # --- per-task grouped bars ---
    fig, ax = plt.subplots(figsize=(12, 5))
    w = 0.26
    ax.bar(x - w, fp_v, width=w, label="FP", color=COL_FP, alpha=0.85)
    ax.bar(x, mse_v, width=w, label="W4-MSE", color=COL_MSE)
    ax.bar(x + w, rkl_v, width=w, label="Naive-RKL", color=COL_RKL)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Primary score")
    ax.set_ylim(0, 1.05)
    ax.axhline(mse_mean, color=COL_MSE, ls="--", lw=1, alpha=0.5)
    ax.axhline(rkl_mean, color=COL_RKL, ls="--", lw=1, alpha=0.5)
    ax.legend(loc="upper right", frameon=True)
    ax.set_title("Qwen3-8B W4A16: per-task accuracy (FP vs W4-MSE vs Naive-RKL)")
    fig.tight_layout()
    p1 = out_dir / f"{model_tag}_rkl_per_task.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    rel_paths["per_task"] = f"figures/{p1.name}"

    # --- delta vs MSE ---
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [COL_RKL if d < -0.05 else "#E09F3E" for d in delta]
    bars = ax.bar(x, delta, color=colors, edgecolor="white", linewidth=0.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Δ score (Naive-RKL − W4-MSE)")
    ax.set_title("Accuracy drop from Naive-RKL vs W4-MSE (negative = worse)")
    for bar, d in zip(bars, delta):
        if d < -0.08:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                d - 0.02,
                f"{d:+.2f}",
                ha="center",
                va="top",
                fontsize=8,
                color=COL_RKL,
            )
    ymin = min(delta + [-0.05])
    ax.set_ylim(min(ymin, -0.85), 0.08)
    fig.tight_layout()
    p2 = out_dir / f"{model_tag}_rkl_delta_vs_mse.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    rel_paths["delta"] = f"figures/{p2.name}"

    # --- mean summary ---
    fig, ax = plt.subplots(figsize=(5.5, 4))
    names = ["FP", "W4-MSE", "Naive-RKL"]
    means = [fp_mean, mse_mean, rkl_mean]
    cols = [COL_FP, COL_MSE, COL_RKL]
    bars = ax.bar(names, means, color=cols, width=0.55)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Mean primary score (10 tasks)")
    ax.set_title("Qwen3-8B: ten-task mean accuracy")
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, m + 0.02, f"{m:.3f}", ha="center", fontsize=11)
    rel_drop = (mse_mean - rkl_mean) / mse_mean * 100 if mse_mean else 0
    ax.annotate(
        f"Naive-RKL vs MSE: Δ {rkl_mean - mse_mean:+.3f}\n(relative −{rel_drop:.0f}%)",
        xy=(2, rkl_mean),
        xytext=(1.35, 0.52),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=COL_RKL),
    )
    fig.tight_layout()
    p3 = out_dir / f"{model_tag}_rkl_mean_summary.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    rel_paths["mean"] = f"figures/{p3.name}"

    return rel_paths
