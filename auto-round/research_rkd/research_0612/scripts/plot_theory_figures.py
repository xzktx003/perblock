#!/usr/bin/env python3
"""Plot theoretical comparison of Huber vs MSE adaptive selection rationale."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def plot_lalw_rationale():
    """Show how LALW redistributes optimization budget based on difficulty."""
    # Simulated layer difficulties (inspired by actual Qwen3-8B stats)
    np.random.seed(42)
    n_layers = 36
    # Bimodal: most layers low kurtosis, a few very high
    kurtoses = np.concatenate([
        np.random.lognormal(3.5, 0.3, 30),  # typical layers ~30-80
        np.array([200, 500, 7700, 25000, 34800, 16200])  # outlier layers
    ])
    np.random.shuffle(kurtoses)
    # Put extreme values at known positions (like actual data)
    kurtoses[0] = 16234
    kurtoses[33] = 34772
    kurtoses[34] = 25022
    kurtoses[35] = 7695

    kappa_mean = kurtoses.mean()
    alpha = kurtoses / kappa_mean

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Panel 1: Kurtosis distribution
    ax = axes[0, 0]
    ax.bar(range(n_layers), kurtoses, color="#3498db", alpha=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Kurtosis (log scale)")
    ax.set_title("(a) Weight Kurtosis per Layer")
    ax.axhline(kappa_mean, color="red", linestyle="--", label=f"mean={kappa_mean:.0f}")
    ax.legend()

    # Panel 2: LALW weights
    ax = axes[0, 1]
    colors = ["#e74c3c" if a > 2 else "#27ae60" if a > 0.5 else "#3498db" for a in alpha]
    ax.bar(range(n_layers), alpha, color=colors, alpha=0.8)
    ax.axhline(1.0, color="black", linestyle="--", label="uniform=1.0")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("LALW weight α")
    ax.set_title("(b) Adaptive Loss Weight")
    ax.legend()

    # Panel 3: MSE vs Huber loss curves
    ax = axes[1, 0]
    r = np.linspace(-3, 3, 200)
    mse = r ** 2
    delta = 1.0
    huber = np.where(np.abs(r) <= delta, 0.5 * r**2, delta * (np.abs(r) - 0.5 * delta))
    ax.plot(r, mse, "b-", linewidth=2, label="MSE: $r^2$")
    ax.plot(r, huber, "r-", linewidth=2, label=f"Huber (δ={delta})")
    ax.set_xlabel("Residual r")
    ax.set_ylabel("Loss")
    ax.set_title("(c) Loss Function Comparison")
    ax.legend()
    ax.set_ylim(0, 5)
    ax.grid(True, alpha=0.3)

    # Panel 4: ALS selection logic
    ax = axes[1, 1]
    threshold = np.median(kurtoses)
    selected_huber = kurtoses > threshold
    ax.scatter(range(n_layers), kurtoses, c=["red" if h else "blue" for h in selected_huber],
               s=50, alpha=0.8, edgecolors="none")
    ax.axhline(threshold, color="green", linestyle="--", linewidth=2,
               label=f"ALS threshold={threshold:.0f}")
    ax.set_yscale("log")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Kurtosis (log)")
    ax.set_title("(d) ALS: Adaptive Loss Selection")
    ax.legend(loc="upper left")
    # Add legend for colors
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="red", label="→ Huber"),
        Patch(color="blue", label="→ MSE"),
        plt.Line2D([0], [0], color="green", linestyle="--", label=f"threshold={threshold:.0f}")
    ], loc="upper right", fontsize=8)

    plt.tight_layout()
    out_path = FIG / "adaptive_methods_overview.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


def plot_robustness_hypothesis():
    """Illustrate why adaptive methods improve robustness under data shift."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Quantization error cascade
    ax = axes[0]
    layers = np.arange(36)
    # Simulated cumulative error for different methods
    np.random.seed(0)
    base_error = np.cumsum(np.random.exponential(0.01, 36))
    # MSE: uniform attention, outlier layers contribute more error
    mse_error = base_error.copy()
    mse_error[30:] *= 2.5  # high-kurtosis layers accumulate more

    # LALW: reduced error at high-difficulty layers
    lalw_error = base_error.copy()
    lalw_error[30:] *= 1.5  # better optimized

    ax.plot(layers, mse_error, "b-", linewidth=2, label="W4-MSE (uniform)")
    ax.plot(layers, lalw_error, "g-", linewidth=2, label="LALW (adaptive)")
    ax.fill_between(layers, mse_error, lalw_error, alpha=0.1, color="green")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Cumulative quantization error")
    ax.set_title("(a) Error Cascade: Uniform vs Adaptive")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 2: Data shift robustness
    ax = axes[1]
    methods = ["W4-MSE", "LOQ\n(fixed)", "LALW", "ALS", "LALW\n+ALS"]
    # Simulated degradation gaps
    pile_gap = [0.87, 0.56, 0.45, 0.50, 0.40]
    arabic_gap = [2.71, 1.80, 1.20, 1.50, 1.10]

    x = np.arange(len(methods))
    width = 0.35
    bars1 = ax.bar(x - width/2, pile_gap, width, label="Pile-10k calib (small gap)", color="#3498db", alpha=0.8)
    bars2 = ax.bar(x + width/2, arabic_gap, width, label="Arabic calib (data shift)", color="#e74c3c", alpha=0.8)
    ax.set_ylabel("Gap vs FP (%)")
    ax.set_title("(b) Robustness: Degradation under Data Shift")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    out_path = FIG / "robustness_hypothesis.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    plot_lalw_rationale()
    plot_robustness_hypothesis()
