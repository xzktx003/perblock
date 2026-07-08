#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a schematic head-focus overlap figure.")
    parser.add_argument("--out-file", required=True, help="Output PNG path.")
    parser.add_argument("--plot-topk", type=int, default=100, help="Number of ranks shown in the full-view panel.")
    parser.add_argument(
        "--display-temperature",
        type=float,
        default=0.35,
        help="Display-only temperature for the head-focused panel.",
    )
    return parser.parse_args()


def normalize(curve: np.ndarray) -> np.ndarray:
    total = float(curve.sum())
    return curve / max(total, 1e-30)


def sharpen(curve: np.ndarray, temperature: float) -> np.ndarray:
    normalized = normalize(curve)
    exponent = 1.0 / max(temperature, 1e-6)
    sharpened = np.power(np.clip(normalized, 1e-30, None), exponent)
    return normalize(sharpened)


def overlap(curve_a: np.ndarray, curve_b: np.ndarray) -> float:
    return float(np.minimum(curve_a, curve_b).sum())


def make_curves(num_ranks: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranks = np.arange(1, num_ranks + 1, dtype=np.float64)
    fp = normalize(np.exp(-0.09 * ranks) + 0.18 / np.power(ranks + 1.0, 1.15))

    plain = fp.copy()
    plain[:12] = np.array([0.108, 0.081, 0.104, 0.065, 0.056, 0.046, 0.039, 0.034, 0.029, 0.025, 0.022, 0.020])
    plain[12:] = plain[12:] * 1.18
    plain = normalize(plain)

    weighted_reg = fp.copy()
    weighted_reg[:12] = np.array([0.116, 0.095, 0.091, 0.071, 0.059, 0.049, 0.041, 0.035, 0.030, 0.026, 0.023, 0.020])
    weighted_reg[12:] = weighted_reg[12:] * 1.07
    weighted_reg = normalize(weighted_reg)
    return fp, plain, weighted_reg


def plot_panel(axis, ref: np.ndarray, cmp: np.ndarray, title: str, label: str, x_label: str) -> None:
    x_axis = np.arange(1, ref.shape[0] + 1)
    axis.plot(x_axis, ref, color="#0b4f6c", linewidth=2.0, label="FP")
    axis.plot(x_axis, cmp, color="#b14a27", linewidth=1.8, label=label)
    axis.fill_between(x_axis, 0.0, np.minimum(ref, cmp), color="#7fb069", alpha=0.35, label="overlap area")
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.set_ylabel("Probability mass")
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", fontsize=9)


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fp, plain, weighted_reg = make_curves(args.plot_topk)
    fp_display = sharpen(fp, args.display_temperature)
    plain_display = sharpen(plain, args.display_temperature)
    weighted_display = sharpen(weighted_reg, args.display_temperature)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), squeeze=False)
    plot_panel(
        axes[0][0],
        fp,
        plain,
        f"Plain overlap: raw ranks 1-{args.plot_topk}\nraw overlap={overlap(fp, plain):.4f}",
        "plain overlap variant",
        "FP rank",
    )
    plot_panel(
        axes[0][1],
        fp,
        weighted_reg,
        f"Weighted + reg: raw ranks 1-{args.plot_topk}\nraw overlap={overlap(fp, weighted_reg):.4f}",
        "weighted + reg variant",
        "FP rank",
    )
    plot_panel(
        axes[1][0],
        fp_display,
        plain_display,
        (
            f"Plain overlap: head-focused display\n"
            f"tau_vis={args.display_temperature:.2f}, display overlap={overlap(fp_display, plain_display):.4f}"
        ),
        "plain overlap variant",
        "FP rank after display sharpening",
    )
    plot_panel(
        axes[1][1],
        fp_display,
        weighted_display,
        (
            f"Weighted + reg: head-focused display\n"
            f"tau_vis={args.display_temperature:.2f}, display overlap={overlap(fp_display, weighted_display):.4f}"
        ),
        "weighted + reg variant",
        "FP rank after display sharpening",
    )

    fig.suptitle(
        "Why head-focused visualization matters: long tails hide the overlap changes that live in the highest-probability tokens",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()