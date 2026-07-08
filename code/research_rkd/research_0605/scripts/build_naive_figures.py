#!/usr/bin/env python3
"""Generate static figures for Naive-RKL anomaly analysis in report.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TASKS = [
    "agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2",
    "arc_challenge", "winogrande", "hellaswag", "piqa", "mathqa",
]
TASK_LABELS = [
    "AGIEval", "MMLU", "GSM8K", "BBH", "TruthfulQA",
    "ARC-C", "WinoGrande", "HellaSwag", "PIQA", "MathQA",
]


def per_layer(loss_data: dict, key: str) -> list[dict]:
    out: dict[int, dict] = {}
    for r in loss_data[key]["per_block"]:
        b = int(r["block"].split(".")[-1])
        out[b] = r
    return [out[i] for i in sorted(out)]


def load_data() -> tuple[dict, dict]:
    loss = json.loads((ROOT / "results" / "loss_dynamics.json").read_text())
    evald = json.loads((ROOT / "results" / "qwen3_8b" / "bit4" / "eval.json").read_text())
    return loss, evald


def fig_layer_loss(naive_final: list[float], band_final: list[float], out: Path) -> None:
    layers = np.arange(len(naive_final))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(layers, naive_final, color="#c0392b", linewidth=1.8, label="Naive-RKL final")
    ax.plot(layers, band_final, color="#27ae60", linewidth=1.8, label="Band-RKL final (ref)")
    ax.axhline(0, color="#666", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Layer index (L0–L34)")
    ax.set_ylabel("Per-block final training loss")
    ax.set_title("Fig 5-1: Per-layer final loss (Naive all negative)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_segment_drift(naive_init: list[float], naive_final: list[float], out: Path) -> None:
    segs = ["L0–L9", "L10–L19", "L20–L29", "L30–L34"]
    bounds = [(0, 10), (10, 20), (20, 30), (30, 35)]

    def seg_mean(vals: list[float], lo: int, hi: int) -> float:
        return float(np.mean(vals[lo:hi]))

    init_m = [seg_mean(naive_init, lo, hi) for lo, hi in bounds]
    final_m = [seg_mean(naive_final, lo, hi) for lo, hi in bounds]
    x = np.arange(len(segs))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w / 2, init_m, w, label="Init loss (mean)", color="#e67e22")
    ax.bar(x + w / 2, final_m, w, label="Final loss (mean)", color="#c0392b")
    ax.axhline(0, color="#666", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(segs)
    ax.set_ylabel("Segment mean loss")
    ax.set_title("Fig 5-2: Naive init vs final loss drift")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_downstream(mse: list[float], naive: list[float], band: list[float], out: Path) -> None:
    x = np.arange(len(TASK_LABELS))
    w = 0.25
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - w, mse, w, label="W4-MSE", color="#7f8c8d")
    ax.bar(x, naive, w, label="Naive-RKL", color="#c0392b")
    ax.bar(x + w, band, w, label="Band-RKL", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(TASK_LABELS, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("lm-eval primary_score (0–1)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fig 5-3: Downstream scores (GSM8K/BBH collapse)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_delta(delta: list[float], out: Path) -> None:
    abs_d = [abs(d) for d in delta]
    colors = ["#922b21" if TASKS[i] in ("gsm8k", "bbh") else "#c0392b" for i in range(len(TASKS))]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(TASK_LABELS))
    ax.barh(y, abs_d, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(TASK_LABELS)
    ax.set_xlabel("|Δ score| = |Naive − MSE|")
    ax.set_title("Fig 5-4: |Score drop| vs W4-MSE (dark = reasoning collapse)")
    ax.grid(True, axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def build_figures() -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    loss_data, evald = load_data()
    naive_layers = per_layer(loss_data, "naive_rkl")
    band_layers = per_layer(loss_data, "band_rkl")
    naive_init = [r["loss_init"] for r in naive_layers]
    naive_final = [r["loss_final"] for r in naive_layers]
    band_final = [r["loss_final"] for r in band_layers]

    mse_s = [evald["results"]["w4_mse"]["task_metrics"][t]["primary_score"] for t in TASKS]
    naive_s = [evald["results"]["w4_rkl"]["task_metrics"][t]["primary_score"] for t in TASKS]
    band_s = [evald["results"]["w4_band_rkl"]["task_metrics"][t]["primary_score"] for t in TASKS]
    delta = [naive_s[i] - mse_s[i] for i in range(len(TASKS))]

    paths = {
        "layer_loss": FIG_DIR / "naive_layer_loss.png",
        "segment_drift": FIG_DIR / "naive_segment_drift.png",
        "downstream": FIG_DIR / "naive_downstream_compare.png",
        "delta": FIG_DIR / "naive_delta_vs_mse.png",
    }
    fig_layer_loss(naive_final, band_final, paths["layer_loss"])
    fig_segment_drift(naive_init, naive_final, paths["segment_drift"])
    fig_downstream(mse_s, naive_s, band_s, paths["downstream"])
    fig_delta(delta, paths["delta"])
    return paths


if __name__ == "__main__":
    built = build_figures()
    for k, p in built.items():
        print(f"wrote {k}: {p}")
