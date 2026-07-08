#!/usr/bin/env python3
"""Generate report figures — distribution curves (§4) + RKL interface diagnostic (§3)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
OVERLAP = FIG / "blockwise_overlap_summary.json"

COLORS = {"w4_mse": "#7f8c8d", "full_rkl": "#c0392b"}


def fig_rkl_interface_problem(out: Path) -> None:
    """§3: W4-MSE vs full-net Band-RKL per-block overlap."""
    data = json.loads(OVERLAP.read_text())
    layers, mse_curve, rkl_curve = [], [], []
    for b in sorted(data["blocks"], key=lambda x: x["block_index"]):
        layers.append(b["block_index"])
        m = b["metrics"]
        mse_curve.append(m["w4_mse"]["overlap_mean"])
        rkl_curve.append(m["full_band"]["overlap_mean"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(layers, mse_curve, "o-", color=COLORS["w4_mse"], label="W4-MSE", markersize=4, linewidth=1.8)
    ax.plot(layers, rkl_curve, "s-", color=COLORS["full_rkl"], label="Full-net Band-RKL", markersize=4, linewidth=1.8)
    ax.axvline(35, color="#bdc3c7", linestyle=":", alpha=0.8)
    ax.text(35.2, min(rkl_curve), "L35", fontsize=8, color="#7f8c8d")
    ax.set_xlabel("Block index")
    ax.set_ylabel("Per-block overlap vs FP")
    ax.set_title("Why full-network RKL fails: wrong interface on middle layers")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-l35", action="store_true", help="Only regenerate §3 block diagram PNG.")
    ap.add_argument("--force-l35", action="store_true", help="Always rerun L35 GPU inference.")
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    if OVERLAP.exists():
        fig_rkl_interface_problem(FIG / "report_mse_vs_fullrkl_blocks.png")

    if args.skip_l35:
        print("skipped L35 (--skip-l35)")
        return

    dist_script = ROOT / "scripts" / "plot_distribution_curves.py"
    summary = FIG / "l35_output_curves_summary.json"
    cmd = [sys.executable, str(dist_script)]
    if summary.exists() and not args.force_l35:
        cmd.append("--skip-inference")
    subprocess.run(cmd, check=True)
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
