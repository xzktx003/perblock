#!/usr/bin/env python3
"""Generate the V15 Llama-3-70B proxy-failure mechanism figure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "code/figures/data/llama3_70b_screen_v15.csv"
OUTPUT_STEM = ROOT / "img/figure1_llama70b_proxy_failure_v15"


def load_screen() -> dict[str, np.ndarray]:
    rows = list(csv.DictReader(DATA.open(encoding="utf-8")))
    return {
        "block": np.asarray([int(row["block"]) for row in rows]),
        "nll": np.asarray([float(row["nll_improvement"]) for row in rows]),
        "margin": np.asarray([float(row["margin_violation"]) for row in rows]),
        "flip_rate": np.asarray([float(row["confident_flip_rate"]) for row in rows]),
        "flips": np.asarray([int(row["confident_flips"]) for row in rows]),
    }


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), constrained_layout=True)

    methods = ["GPTQ", "RTN", "Projected\ncandidate", "AutoRound\n200-step"]
    ppl = np.asarray([7.5618847, 9.2620968, 169.2124993, 6201.4065923])
    colors = ["#2468A2", "#8093A0", "#E5A12B", "#C94C4C"]
    bars = axes[0].bar(methods, ppl, color=colors, width=0.68)
    axes[0].set_yscale("log")
    axes[0].set_ylim(5, 15000)
    axes[0].set_ylabel("WikiText-2 perplexity (log scale, lower is better)")
    axes[0].set_title("(a) Local optimization crosses a deployment cliff", loc="left", weight="bold")
    axes[0].grid(axis="y", which="both", color="#D8DEE5", linewidth=0.7, alpha=0.7)
    for bar, value in zip(bars, ppl, strict=True):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.15,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            weight="bold",
        )
    axes[0].text(
        0.02,
        0.96,
        "Same W3/G128 neighborhood (3.531–3.534 packed bpw)",
        transform=axes[0].transAxes,
        va="top",
        color="#34495E",
        fontsize=9,
    )
    axes[0].annotate(
        "Layer-0 reconstruction loss:\n0.000512 → 0.000001",
        xy=(3, ppl[3]),
        xytext=(1.15, 1700),
        arrowprops={"arrowstyle": "->", "color": "#C94C4C", "lw": 1.2},
        color="#8C2F39",
        fontsize=9,
    )

    screen = load_screen()
    positive = screen["nll"] >= 1e-5
    x = screen["nll"][positive]
    y = screen["margin"][positive]
    rates = screen["flip_rate"][positive]
    sizes = 24 + 90 * np.sqrt(np.clip(rates / rates.max(), 0, 1))
    scatter = axes[1].scatter(
        x,
        y,
        c=np.log10(np.maximum(rates, 1e-5)),
        s=sizes,
        cmap="magma_r",
        alpha=0.83,
        edgecolor="white",
        linewidth=0.45,
    )
    axes[1].axhspan(0, 0.01, color="#CDEED8", alpha=0.7, label="Certified margin region")
    axes[1].axhline(0.01, color="#28875A", linestyle="--", linewidth=1.1)
    axes[1].set_xlim(-0.002, 0.145)
    axes[1].set_ylim(0, 0.55)
    axes[1].set_xlabel("Validation NLL improvement from one block (higher is better)")
    axes[1].set_ylabel("Anchor margin violation (lower is better)")
    axes[1].set_title("(b) NLL gains do not imply decision safety", loc="left", weight="bold")
    axes[1].grid(color="#D8DEE5", linewidth=0.7, alpha=0.55)
    axes[1].text(
        0.03,
        0.95,
        "45/80 blocks improve NLL\n0/80 pass all risk gates",
        transform=axes[1].transAxes,
        ha="left",
        va="top",
        fontsize=10,
        weight="bold",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD3DC"},
    )
    annotation_offsets = {1: (-34, -15), 3: (-34, 8), 12: (5, 8)}
    for block in (1, 3, 12):
        index = np.flatnonzero(screen["block"] == block)[0]
        axes[1].annotate(
            f"block {block}",
            (screen["nll"][index], screen["margin"][index]),
            xytext=annotation_offsets[block],
            textcoords="offset points",
            fontsize=8,
        )
    colorbar = fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.025)
    ticks = np.asarray([1e-3, 1e-2, 4e-2])
    colorbar.set_ticks(np.log10(ticks))
    colorbar.set_ticklabels(["0.1%", "1%", "4%"])
    colorbar.set_label("Confident top-1 flip rate")

    fig.suptitle(
        "Llama 3 70B at W3: a better local proxy can be a worse deployment action",
        fontsize=14,
        weight="bold",
    )
    for suffix in ("pdf", "svg"):
        output_path = OUTPUT_STEM.with_suffix(f".{suffix}")
        fig.savefig(output_path, dpi=220, bbox_inches="tight")
        if suffix == "svg":
            # Matplotlib writes multi-line SVG path data with trailing spaces.
            # Normalize the text artifact so repository whitespace checks stay clean.
            svg_text = output_path.read_text(encoding="utf-8")
            output_path.write_text(
                "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
                encoding="utf-8",
            )
    plt.close(fig)


if __name__ == "__main__":
    main()
