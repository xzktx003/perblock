#!/usr/bin/env python3
"""
Generate weight-gradient heatmaps and cross-model / cross-dataset comparison
plots from the .npz files produced by compute_weight_gradients.py.

Produces:
  1. Per-model heatmap: sample × layer weight-gradient Frobenius (log scale)
  2. Cross-dataset comparison: mean layer profile overlay for all datasets
  3. Cross-model comparison: mean layer profile overlay for all models
  4. Attn vs MLP decomposition per layer
  5. CV (coefficient of variation) profile → sample consensus
  6. Per-module breakdown heatmaps

Usage:
    python plot_weight_grad_heatmaps.py --data-root ../data --fig-dir ../figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from matplotlib.gridspec import GridSpec

# ── colour palette ──────────────────────────────────────────────────
DATASET_COLORS = {
    "gpqa": "#e41a1c",
    "gsm8k": "#377eb8",
    "humaneval": "#4daf4a",
    "mmlu": "#984ea3",
}
MODEL_COLORS = {
    "Qwen3-0.6B": "#e41a1c",
    "Qwen3-4B-Instruct-2507": "#377eb8",
    "Qwen3-8B": "#4daf4a",
    "Qwen3.5-9B": "#984ea3",
}
MODEL_SHORT = {
    "Qwen3-0.6B": "Q3-0.6B",
    "Qwen3-4B-Instruct-2507": "Q3-4B",
    "Qwen3-8B": "Q3-8B",
    "Qwen3.5-9B": "Q3.5-9B",
}

EPS = 1e-12


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="Root containing model sub-dirs.")
    p.add_argument("--fig-dir", required=True, help="Output figures directory.")
    return p.parse_args()


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def savefig(fig, path: Path, dpi=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# =====================================================================
# 1. Per-model × per-dataset  sample×layer heatmap (log Frobenius)
# =====================================================================
def plot_sample_layer_heatmap(data: dict, model_name: str, ds_name: str, fig_dir: Path):
    log_frob = data["log_frob_matrix"]   # (S, L)
    n_samples, n_layers = log_frob.shape

    fig, ax = plt.subplots(figsize=(max(n_layers * 0.3, 8), max(n_samples * 0.08, 4)))
    im = ax.imshow(log_frob, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Sample index")
    ax.set_title(f"Weight Grad log‖∇W‖_F  —  {MODEL_SHORT.get(model_name, model_name)} / {ds_name}")
    fig.colorbar(im, ax=ax, label="log ‖∂L/∂W‖_F")

    savefig(fig, fig_dir / f"heatmap_{model_name}_{ds_name}.png")


# =====================================================================
# 2. Per-model: all datasets overlay (mean log-Frobenius profile)
# =====================================================================
def plot_dataset_overlay(all_data: dict[str, dict], model_name: str, fig_dir: Path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    ax0, ax1 = axes
    for ds_name, data in sorted(all_data.items()):
        mean_log = data["mean_log_frob"]
        std_log = data["std_log_frob"]
        x = np.arange(len(mean_log))
        color = DATASET_COLORS.get(ds_name, "gray")
        ax0.plot(x, mean_log, label=ds_name, color=color, linewidth=1.5)
        ax0.fill_between(x, mean_log - std_log, mean_log + std_log, alpha=0.15, color=color)

        mean_share = data["mean_share"]
        ax1.plot(x, mean_share, label=ds_name, color=color, linewidth=1.5)

    ax0.set_ylabel("Mean log ‖∂L/∂W‖_F")
    ax0.set_title(f"Weight Grad Profile — {MODEL_SHORT.get(model_name, model_name)}")
    ax0.legend(fontsize=9)
    ax0.grid(True, alpha=0.3)

    ax1.set_xlabel("Layer index")
    ax1.set_ylabel("Mean gradient share")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9)

    savefig(fig, fig_dir / f"overlay_datasets_{model_name}.png")


# =====================================================================
# 3. Cross-model comparison for each dataset
# =====================================================================
def plot_model_overlay(model_data: dict[str, dict], ds_name: str, fig_dir: Path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax0, ax1 = axes

    for model_name, data in sorted(model_data.items()):
        mean_log = data["mean_log_frob"]
        cv = data["cv_frob"]
        x = np.arange(len(mean_log))
        color = MODEL_COLORS.get(model_name, "gray")
        label = MODEL_SHORT.get(model_name, model_name)
        # Normalize layer axis to [0, 1] for cross-model comparison
        x_norm = x / max(len(x) - 1, 1)
        ax0.plot(x_norm, mean_log, label=label, color=color, linewidth=1.5)
        ax1.plot(x_norm, cv, label=label, color=color, linewidth=1.5)

    ax0.set_ylabel("Mean log ‖∂L/∂W‖_F")
    ax0.set_title(f"Cross-Model Weight Grad Profile — {ds_name}")
    ax0.legend(fontsize=9)
    ax0.grid(True, alpha=0.3)

    ax1.set_xlabel("Normalized layer position")
    ax1.set_ylabel("CV (cross-sample variance)")
    ax1.set_title("Gradient Consensus (lower CV → samples agree more)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    savefig(fig, fig_dir / f"overlay_models_{ds_name}.png")


# =====================================================================
# 4. Attn vs MLP decomposition
# =====================================================================
def plot_attn_mlp_decomposition(all_data: dict[str, dict], model_name: str, fig_dir: Path):
    n_ds = len(all_data)
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 5), squeeze=False)

    for i, (ds_name, data) in enumerate(sorted(all_data.items())):
        ax = axes[0, i]
        mean_attn = data["attn_frob_matrix"].mean(axis=0)
        mean_mlp = data["mlp_frob_matrix"].mean(axis=0)
        x = np.arange(len(mean_attn))
        ax.bar(x - 0.2, mean_attn, width=0.4, label="Attn", color="#4c72b0", alpha=0.8)
        ax.bar(x + 0.2, mean_mlp, width=0.4, label="MLP", color="#dd8452", alpha=0.8)
        ax.set_xlabel("Layer")
        ax.set_title(f"{ds_name}")
        ax.legend(fontsize=8)
        if i == 0:
            ax.set_ylabel("Mean ‖∂L/∂W‖_F")

    fig.suptitle(f"Attn vs MLP Weight Gradient — {MODEL_SHORT.get(model_name, model_name)}", fontsize=13)
    savefig(fig, fig_dir / f"attn_mlp_{model_name}.png")


# =====================================================================
# 5. Layer entropy distribution (boxplot)
# =====================================================================
def plot_layer_entropy_comparison(all_data: dict[str, dict], model_name: str, fig_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5))
    labels, data_list = [], []
    for ds_name, data in sorted(all_data.items()):
        labels.append(ds_name)
        data_list.append(data["layer_entropies"])

    bp = ax.boxplot(data_list, labels=labels, patch_artist=True, showmeans=True)
    colors = [DATASET_COLORS.get(l, "gray") for l in labels]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.4)

    ax.set_ylabel("Normalised layer entropy of ‖∂L/∂W‖_F share")
    ax.set_title(f"Gradient-Share Layer Entropy — {MODEL_SHORT.get(model_name, model_name)}")
    ax.grid(True, alpha=0.3, axis="y")
    savefig(fig, fig_dir / f"layer_entropy_{model_name}.png")


# =====================================================================
# 6. Grand summary: model × dataset mean-entropy table as heatmap
# =====================================================================
def plot_grand_summary(grand: dict[str, dict[str, float]], fig_dir: Path):
    """grand[model_name][ds_name] = mean_layer_entropy"""
    models = sorted(grand.keys())
    datasets = sorted({ds for m in grand.values() for ds in m})
    mat = np.full((len(models), len(datasets)), np.nan)
    for i, m in enumerate(models):
        for j, d in enumerate(datasets):
            mat[i, j] = grand[m].get(d, np.nan)

    fig, ax = plt.subplots(figsize=(max(len(datasets) * 2, 6), max(len(models) * 1.2, 4)))
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([MODEL_SHORT.get(m, m) for m in models])
    for i in range(len(models)):
        for j in range(len(datasets)):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=10)
    fig.colorbar(im, ax=ax, label="Mean layer entropy")
    ax.set_title("Weight-Gradient Layer Entropy: Model × Dataset")
    savefig(fig, fig_dir / f"grand_summary_layer_entropy.png")


# =====================================================================
# 7. Per-module heatmap (one figure per model, all datasets, one module)
# =====================================================================
def plot_per_module_profiles(all_data: dict[str, dict], model_name: str,
                             modules: list[str], fig_dir: Path):
    key_modules = [m for m in ["q_proj", "k_proj", "v_proj", "o_proj",
                                "gate_proj", "up_proj", "down_proj"] if m in modules]
    if not key_modules:
        return

    n_mod = len(key_modules)
    fig, axes = plt.subplots(n_mod, 1, figsize=(12, 3 * n_mod), sharex=True)
    if n_mod == 1:
        axes = [axes]

    for mi, mod_name in enumerate(key_modules):
        ax = axes[mi]
        for ds_name, data in sorted(all_data.items()):
            key = f"module_{mod_name}_frob"
            if key not in data:
                continue
            mat = data[key]  # (S, L)
            mean_profile = mat.mean(axis=0)
            x = np.arange(len(mean_profile))
            color = DATASET_COLORS.get(ds_name, "gray")
            ax.plot(x, np.log(np.clip(mean_profile, EPS, None)),
                    label=ds_name, color=color, linewidth=1.2)
        ax.set_ylabel(f"log ‖∂L/∂{mod_name}‖_F")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Layer index")
    fig.suptitle(f"Per-Module Weight Gradient — {MODEL_SHORT.get(model_name, model_name)}", fontsize=13)
    savefig(fig, fig_dir / f"per_module_{model_name}.png")


# =====================================================================
# 8. Gradient share consistency heatmap  (sample × layer, shared colorbar)
# =====================================================================
def plot_share_heatmaps(all_data: dict[str, dict], model_name: str, fig_dir: Path):
    n_ds = len(all_data)
    if n_ds == 0:
        return
    fig, axes = plt.subplots(1, n_ds, figsize=(5 * n_ds, 6), squeeze=False)
    vmin = min(d["share_matrix"].min() for d in all_data.values())
    vmax = max(d["share_matrix"].max() for d in all_data.values())

    for i, (ds_name, data) in enumerate(sorted(all_data.items())):
        ax = axes[0, i]
        im = ax.imshow(data["share_matrix"], aspect="auto", cmap="viridis",
                        vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_xlabel("Layer")
        ax.set_title(ds_name)
        if i == 0:
            ax.set_ylabel("Sample")

    fig.suptitle(f"Gradient Share — {MODEL_SHORT.get(model_name, model_name)}", fontsize=13)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="share of ‖∂L/∂W‖_F", shrink=0.8)
    savefig(fig, fig_dir / f"share_heatmap_{model_name}.png")


# =====================================================================
# Main
# =====================================================================
def main():
    args = parse_args()
    data_root = Path(args.data_root)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Discover model dirs
    model_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    if not model_dirs:
        print("[ERROR] No model directories found under", data_root)
        return

    grand_entropy: dict[str, dict[str, float]] = {}
    # For cross-model plots: ds_name → {model_name: data}
    cross_model: dict[str, dict[str, dict]] = {}

    for model_dir in model_dirs:
        model_name = model_dir.name
        ds_dirs = sorted([d for d in model_dir.iterdir() if d.is_dir()])
        all_data: dict[str, dict] = {}

        for ds_dir in ds_dirs:
            npz_path = ds_dir / "weight_gradients.npz"
            if not npz_path.exists():
                continue
            ds_name = ds_dir.name
            data = load_npz(npz_path)
            all_data[ds_name] = data

            # 1. Individual heatmap
            plot_sample_layer_heatmap(data, model_name, ds_name, fig_dir)

            # Collect for cross-model
            if ds_name not in cross_model:
                cross_model[ds_name] = {}
            cross_model[ds_name][model_name] = data

        if not all_data:
            continue

        # Determine modules from first dataset
        first_data = next(iter(all_data.values()))
        modules = [k.replace("module_", "").replace("_frob", "")
                   for k in first_data if k.startswith("module_") and k.endswith("_frob")]
        modules = sorted(set(modules))

        # 2. Dataset overlay
        plot_dataset_overlay(all_data, model_name, fig_dir)
        # 4. Attn vs MLP
        plot_attn_mlp_decomposition(all_data, model_name, fig_dir)
        # 5. Layer entropy
        plot_layer_entropy_comparison(all_data, model_name, fig_dir)
        # 7. Per-module profiles
        plot_per_module_profiles(all_data, model_name, modules, fig_dir)
        # 8. Share heatmaps
        plot_share_heatmaps(all_data, model_name, fig_dir)

        # Grand summary
        grand_entropy[model_name] = {}
        for ds_name, data in all_data.items():
            grand_entropy[model_name][ds_name] = float(data["layer_entropies"].mean())

    # 3. Cross-model
    for ds_name, model_data in cross_model.items():
        plot_model_overlay(model_data, ds_name, fig_dir)

    # 6. Grand summary table
    if grand_entropy:
        plot_grand_summary(grand_entropy, fig_dir)

    print("\n[COMPLETE] All figures generated.")


if __name__ == "__main__":
    main()
