#!/usr/bin/env python3
"""Plot Huber vs MSE element-wise loss and gradient (report §2.3)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
DELTA = 1.0


def mse_loss(r: np.ndarray) -> np.ndarray:
    return r**2


def huber_loss(r: np.ndarray, delta: float) -> np.ndarray:
    abs_r = np.abs(r)
    quad = 0.5 * r**2
    lin = delta * (abs_r - 0.5 * delta)
    return np.where(abs_r <= delta, quad, lin)


def mse_grad(r: np.ndarray) -> np.ndarray:
    return 2 * r


def huber_grad(r: np.ndarray, delta: float) -> np.ndarray:
    abs_r = np.abs(r)
    return np.where(abs_r <= delta, r, delta * np.sign(r))


def example_mixture_loss(n_bulk: int = 100, n_out: int = 5, bulk_scale: float = 0.3, out_scale: float = 3.0) -> tuple[float, float]:
    bulk = np.random.default_rng(0).normal(0, bulk_scale, n_bulk)
    out = np.random.default_rng(1).normal(0, out_scale, n_out)
    r = np.concatenate([bulk, out])
    return float(np.mean(mse_loss(r))), float(np.mean(huber_loss(r, DELTA)))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    r = np.linspace(-5, 5, 800)
    mse = mse_loss(r)
    hub = huber_loss(r, DELTA)
    gmse = mse_grad(r)
    ghub = huber_grad(r, DELTA)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    ax = axes[0]
    ax.plot(r, mse, color="#7f8c8d", linewidth=2.2, label="MSE: r²")
    ax.plot(r, hub, color="#8e44ad", linewidth=2.2, label=f"Huber ℓ_δ (δ={DELTA})")
    ax.axvline(DELTA, color="#bdc3c7", linestyle=":", linewidth=1)
    ax.axvline(-DELTA, color="#bdc3c7", linestyle=":", linewidth=1)
    ax.text(DELTA + 0.05, 0.15, "δ", fontsize=9, color="#7f8c8d")
    ax.text(-DELTA - 0.25, 0.15, "−δ", fontsize=9, color="#7f8c8d")
    ax.set_xlabel("residual r = h_i − ĥ_i")
    ax.set_ylabel("per-dim loss ℓ(r)")
    ax.set_title("(a) loss shape: quadratic near 0, linear in tails")
    ax.legend(fontsize=8, loc="upper center")
    ax.grid(True, alpha=0.25)
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0, 4.5)

    ax = axes[1]
    ax.plot(r, gmse, color="#7f8c8d", linewidth=2.2, label="MSE grad: 2r")
    ax.plot(r, ghub, color="#8e44ad", linewidth=2.2, label=f"Huber grad (δ={DELTA})")
    ax.axvline(DELTA, color="#bdc3c7", linestyle=":", linewidth=1)
    ax.axvline(-DELTA, color="#bdc3c7", linestyle=":", linewidth=1)
    ax.axhline(DELTA, color="#8e44ad", linestyle="--", alpha=0.35, linewidth=1)
    ax.axhline(-DELTA, color="#8e44ad", linestyle="--", alpha=0.35, linewidth=1)
    ax.set_xlabel("residual r")
    ax.set_ylabel("gradient ∂ℓ/∂r")
    ax.set_title("(b) Huber gradient saturates when |r|>δ")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.25)
    ax.set_ylim(-5, 5)

    ax = axes[2]
    rng = np.random.default_rng(42)
    n_dims = 105
    # bulk: many small residuals; tail: few large outliers (typical in cascade)
    residuals = np.concatenate([
        rng.normal(0, 0.35, 100),
        rng.uniform(2.0, 4.0, 5) * rng.choice([-1, 1], 5),
    ])
    idx = np.arange(n_dims)
    mse_contrib = mse_loss(residuals)
    hub_contrib = huber_loss(residuals, DELTA)
    colors = np.where(np.abs(residuals) > DELTA, "#e74c3c", "#3498db")

    ax.bar(idx, mse_contrib, color=colors, alpha=0.45, label="MSE per-dim r²")
    ax.plot(idx, hub_contrib, "o", color="#8e44ad", markersize=3.5, label="Huber per-dim ℓ(r)")
    ax.set_xlabel("hidden dim index i (100 bulk + 5 outliers)")
    ax.set_ylabel("per-dim ℓ(r_i)")
    ax.set_title("(c) outliers dominate MSE sum; Huber caps tails")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.25)

    mse_mean, hub_mean = example_mixture_loss()
    fig.text(
        0.5,
        0.01,
        f"example mean loss: MSE={mse_mean:.3f}, Huber={hub_mean:.3f} (δ={DELTA}; red bars = |r|>δ)",
        ha="center",
        fontsize=9,
        color="#555",
    )

    fig.suptitle("Huber vs MSE for middle-layer hidden alignment", fontsize=11, y=1.02)
    fig.tight_layout()
    out = FIG / "report_huber_vs_mse.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
