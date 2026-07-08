#!/usr/bin/env python3
"""Phase-1 diagnostic figures: Band-RKL lr×0.25 vs W4-MSE (convergence + FP overlap)."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
FIG_DIR = ROOT / "results" / "figures"
PY = "/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python"
OVERLAP_SCRIPT = WORKSPACE / "research_rkd" / "research_0518" / "scripts" / "analyze_blockwise_overlap.py"
PROMPTS = WORKSPACE / "research_rkd" / "research_0518" / "data" / "probe_prompts.json"
TRANSFORMERS_SRC = WORKSPACE / "research" / "research-20260406" / "third_party" / "transformers_main"

BLOCK_RE = re.compile(
    r"Quantizing (model\.layers\.\d+).*?"
    r"loss iter 0: ([-\d.eE+]+) -> iter (\d+): ([-\d.eE+]+)",
    re.DOTALL,
)

# W4-MSE vs Band-RKL baseline vs optional RKL+KL joint.
METHODS = ("w4_mse", "band_lr025", "joint_a005")

LOSS_SOURCES = {
    "w4_mse": WORKSPACE / "research" / "research_0528" / "exp2_rkl_loss" / "logs" / "qwen3_8b_mse_quant.log",
    "band_lr025": WORKSPACE / "research_rkd" / "research_0605" / "logs" / "qwen3_8b_band_rkl_lr025_quant.log",
    "joint_a005": ROOT / "logs" / "qwen3_8b_band_rkl_kl_a005_quant.log",
}

MODEL_PATHS = {
    "w4_mse": WORKSPACE / "research" / "research_0528" / "exp2_rkl_loss" / "results" / "qwen3_8b" / "bit4" / "models" / "mse",
    "band_lr025": WORKSPACE / "research_rkd" / "research_0605" / "results" / "qwen3_8b" / "bit4" / "models" / "band_rkl_lr025",
    "joint_a005": ROOT / "results" / "qwen3_8b" / "bit4" / "models" / "band_rkl_kl_a005",
}

COLORS = {
    "w4_mse": "#7f8c8d",
    "band_lr025": "#2980b9",
    "joint_a005": "#e67e22",
    "fp": "#2c3e50",
}

LABELS = {
    "w4_mse": "W4-MSE",
    "band_lr025": "Band-RKL lr×0.25",
    "joint_a005": "RKL+KL joint (λ_fwd=0.05)",
}


def parse_quant_log(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    by_layer: dict[int, dict] = {}
    for m in BLOCK_RE.finditer(text):
        layer = int(re.search(r"layers\.(\d+)", m.group(1)).group(1))
        init = float(m.group(2))
        final = float(m.group(4))
        row = {
            "layer": layer,
            "loss_init": init,
            "loss_final": final,
            "best_iter": int(m.group(3)),
            "drop": init - final,
            "rel_drop": (init - final) / max(abs(init), 1e-12),
        }
        if layer not in by_layer or row["best_iter"] >= by_layer[layer]["best_iter"]:
            by_layer[layer] = row
    return [by_layer[k] for k in sorted(by_layer)]


def fig_layer_final_loss(all_loss: dict[str, list[dict]], out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    mse = all_loss.get("w4_mse", [])
    band = all_loss.get("band_lr025", [])
    if mse:
        layers = [r["layer"] for r in mse]
        axes[0].plot(layers, [r["loss_init"] for r in mse], "o--", color=COLORS["w4_mse"], alpha=0.45, markersize=3, label="init")
        axes[0].plot(layers, [r["loss_final"] for r in mse], "o-", color=COLORS["w4_mse"], linewidth=1.8, label="final")
        axes[0].set_ylabel("Hidden MSE loss")
        axes[0].set_title("(a) W4-MSE per-block loss (init → best iter)")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)

    ax_band = axes[1]
    for key in ("band_lr025", "joint_a005"):
        rows = all_loss.get(key, [])
        if not rows:
            continue
        layers = [r["layer"] for r in rows]
        ax_band.plot(layers, [r["loss_final"] for r in rows], "o-", color=COLORS[key], linewidth=1.6, label=LABELS[key])
    ax_band.set_ylabel("Band-RKL / joint loss (final)")
    ax_band.set_title("(b) Band-RKL & RKL+KL joint — per-block final training loss")
    ax_band.legend(fontsize=8)
    ax_band.grid(True, alpha=0.25)

    axes[1].set_xlabel("Layer index (L0–L34)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_layer_loss_drop(all_loss: dict[str, list[dict]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for key in ("w4_mse", "band_lr025", "joint_a005"):
        rows = all_loss.get(key, [])
        if not rows:
            continue
        layers = [r["layer"] for r in rows]
        ax.plot(layers, [r["rel_drop"] for r in rows], "o-", color=COLORS[key], linewidth=1.5, markersize=3, label=LABELS[key])
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Relative loss drop (init − final) / |init|")
    ax.set_title("Per-layer convergence: relative loss reduction (different loss metrics)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_init_final_descent(all_loss: dict[str, list[dict]], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key in zip(axes, METHODS):
        rows = all_loss.get(key, [])
        if not rows:
            continue
        scale = 1e4 if key == "w4_mse" else 1.0
        for r in rows:
            y0, y1 = r["loss_init"] * scale, r["loss_final"] * scale
            ax.plot([0, 1], [y0, y1], color=plt.cm.viridis(r["layer"] / 34), alpha=0.35, linewidth=0.8)
        for li in (0, 17, 34):
            row = next((x for x in rows if x["layer"] == li), None)
            if not row:
                continue
            y0, y1 = row["loss_init"] * scale, row["loss_final"] * scale
            ax.plot([0, 1], [y0, y1], "o-", linewidth=2.2, label=f"L{li}")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["iter 0", "best iter"])
        ax.set_ylabel("MSE ×10⁴" if key == "w4_mse" else "Band-RKL loss")
        ax.set_title(f"{LABELS[key]}: block-wise descent")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_blockwise_overlap(gpu: int = 6, force: bool = False) -> Path:
    summary = FIG_DIR / "blockwise_overlap_summary.json"
    figure = FIG_DIR / "blockwise_overlap.png"
    if not force and summary.is_file() and figure.is_file():
        data = json.loads(summary.read_text(encoding="utf-8"))
        names = {m["name"] for m in data.get("compare_models", [])}
        if names == set(METHODS):
            return figure

    fp = "/data01/datasets/Qwen3-8B"
    compares = []
    for key in METHODS:
        p = MODEL_PATHS[key]
        if p.is_dir() or (p.is_symlink() and p.resolve().is_dir()):
            compares.append(f"{key}={p.resolve()}")

    cmd = [
        PY,
        str(OVERLAP_SCRIPT),
        "--reference-model",
        f"fp={fp}",
        *sum([["--compare-model", c] for c in compares], []),
        "--prompts-file",
        str(PROMPTS),
        "--summary-file",
        str(summary),
        "--figure-file",
        str(figure),
        "--device",
        "cuda:0",
        "--dtype",
        "bfloat16",
        "--temperature",
        "0.65",
        "--topk",
        "64",
        "--num-positions",
        "32",
        "--trust-remote-code",
        "--transformers-src",
        str(TRANSFORMERS_SRC),
    ]
    env = {**dict(__import__("os").environ), "CUDA_VISIBLE_DEVICES": str(gpu)}
    subprocess.run(cmd, env=env, check=True)
    return figure


def _overlap_stats(blocks: list[dict]) -> dict:
    mse = [b["metrics"]["w4_mse"]["overlap_mean"] for b in blocks]
    stats = {
        "mse_mean": float(np.mean(mse)),
        "n_blocks": len(blocks),
    }
    for key in ("band_lr025", "joint_a005"):
        if key not in blocks[0].get("metrics", {}):
            continue
        vals = [b["metrics"][key]["overlap_mean"] for b in blocks]
        delta = [vals[i] - mse[i] for i in range(len(blocks))]
        stats[f"{key}_mean"] = float(np.mean(vals))
        stats[f"{key}_delta_vs_mse"] = float(np.mean(delta))
        stats[f"{key}_wins"] = sum(1 for d in delta if d > 0)
    # legacy aliases
    if "band_lr025_mean" in stats:
        stats["band_mean"] = stats["band_lr025_mean"]
        stats["delta_mean"] = stats["band_lr025_delta_vs_mse"]
        stats["band_wins"] = stats["band_lr025_wins"]
    return stats


def fig_overlap_curves(summary_path: Path, out: Path) -> dict:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    blocks = data["blocks"]
    x = [b["block_index"] for b in blocks]
    stats = _overlap_stats(blocks)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for key in METHODS:
        if key not in blocks[0].get("metrics", {}):
            continue
        vals = [b["metrics"][key]["overlap_mean"] for b in blocks]
        ax.plot(x, vals, "o-", color=COLORS[key], linewidth=1.8, markersize=3, label=LABELS[key])
    ax.axhline(stats["mse_mean"], color=COLORS["w4_mse"], linestyle=":", alpha=0.5, linewidth=0.8)
    ax.set_xlabel("Block index (layer)")
    ax.set_ylabel("Overlap area vs FP (τ=0.65, topk=64)")
    ax.set_title("Per-block next-token distribution overlap with FP teacher")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4), sharex=True, sharey=True)
    for ax2, key in zip(axes2, ("band_lr025", "joint_a005")):
        if key not in blocks[0].get("metrics", {}):
            ax2.set_visible(False)
            continue
        delta = [b["metrics"][key]["overlap_mean"] - b["metrics"]["w4_mse"]["overlap_mean"] for b in blocks]
        colors = ["#27ae60" if d > 0 else "#c0392b" for d in delta]
        ax2.bar(x, delta, color=colors, alpha=0.75, width=0.85)
        ax2.axhline(0, color="#666", linestyle="--", linewidth=0.8)
        wins = stats.get(f"{key}_wins", 0)
        ax2.set_xlabel("Block index")
        ax2.set_ylabel("Δ overlap vs MSE")
        ax2.set_title(f"{LABELS[key]} − MSE ({wins}/{stats['n_blocks']} wins)")
        ax2.grid(True, alpha=0.25, axis="y")
    delta_out = FIG_DIR / "overlap_delta_vs_mse.png"
    fig2.tight_layout()
    fig2.savefig(delta_out, dpi=150)
    plt.close(fig2)

    return {"stats": stats, "figure": str(out), "delta_figure": str(delta_out)}


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=6)
    p.add_argument("--skip-overlap", action="store_true")
    p.add_argument("--force-overlap", action="store_true")
    args = p.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_loss = {k: parse_quant_log(v) for k, v in LOSS_SOURCES.items()}
    (FIG_DIR / "layer_loss_parsed.json").write_text(
        json.dumps(all_loss, indent=2) + "\n", encoding="utf-8"
    )

    paths = {
        "layer_final": FIG_DIR / "layer_final_loss.png",
        "layer_drop": FIG_DIR / "layer_rel_drop.png",
        "descent": FIG_DIR / "layer_loss_descent.png",
    }
    fig_layer_final_loss(all_loss, paths["layer_final"])
    fig_layer_loss_drop(all_loss, paths["layer_drop"])
    fig_init_final_descent(all_loss, paths["descent"])

    meta = {"loss_figures": {k: str(v) for k, v in paths.items()}, "methods": list(METHODS)}

    if not args.skip_overlap:
        try:
            run_blockwise_overlap(args.gpu, force=args.force_overlap)
            summary = FIG_DIR / "blockwise_overlap_summary.json"
            overlap_curve = FIG_DIR / "overlap_vs_fp.png"
            meta["overlap"] = fig_overlap_curves(summary, overlap_curve)
        except Exception as e:
            meta["overlap_error"] = str(e)
            print(f"overlap analysis failed: {e}", file=sys.stderr)
    else:
        summary = FIG_DIR / "blockwise_overlap_summary.json"
        if summary.is_file():
            meta["overlap"] = fig_overlap_curves(summary, FIG_DIR / "overlap_vs_fp.png")

    (FIG_DIR / "figure_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for k, v in paths.items():
        print(f"wrote {k}: {v}")
    if "overlap" in meta:
        print(f"wrote overlap: {meta['overlap']['figure']}")
        print("overlap stats:", meta["overlap"].get("stats"))


if __name__ == "__main__":
    main()
