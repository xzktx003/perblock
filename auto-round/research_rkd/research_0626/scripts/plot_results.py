#!/usr/bin/env python3
"""Plot SimSelect-LOQ vs baselines gap comparison (research_0626).

Reads results/comparison_summary.json (produced by collect_results.py) and
emits two figures:
  * figures/gap_comparison_standard.png  — 7-task mean gap per method per calib
  * figures/gap_comparison_hard.png      — humaneval_plus gap per method per calib
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "comparison_summary.json"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
CALIBS = ["pile", "arabic", "gsm8k"]
METHODS = ["W4-MSE", "LOQ", "LALW+ALS", "SimSelect-LOQ"]
COLORS = {"W4-MSE": "#95A5A6", "LOQ": "#3498DB", "LALW+ALS": "#E67E22", "SimSelect-LOQ": "#E74C3C"}


def gap(score, fp):
    if score is None:
        return None
    return (fp - score) / fp * 100


def main():
    if not SUMMARY.exists():
        print(f"[plot] {SUMMARY} not found; run collect_results.py first")
        return
    data = json.loads(SUMMARY.read_text())
    fp_std = data["fp_standard"]
    fp_mean = sum(fp_std.values()) / len(fp_std)
    fp_he = data["fp_hard"]["humaneval_plus"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # --- Standard 7-task mean gap ---
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(CALIBS))
    width = 0.2
    for i, m in enumerate(METHODS):
        vals = []
        for calib in CALIBS:
            if m == "SimSelect-LOQ":
                s = data.get(f"simselect_{calib}", {}).get("standard", {})
            else:
                s = data["baselines_standard"][calib][m]
                s = dict(zip(STANDARD_TASKS, s))
            present = [s[t] for t in STANDARD_TASKS if s.get(t) is not None]
            mean = sum(present) / len(present) if present else None
            vals.append(gap(mean, fp_mean))
        ax.bar(x + (i - 1.5) * width, [v if v is not None else 0 for v in vals],
               width, label=m, color=COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CALIBS])
    ax.set_ylabel("7-task mean gap vs FP (%)")
    ax.set_title("SimSelect-LOQ vs baselines — 7 standard tasks (lower is better)")
    ax.axhline(0, color="k", linewidth=0.6)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gap_comparison_standard.png", dpi=140)
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'gap_comparison_standard.png'}")

    # --- Hard: humaneval_plus gap ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(METHODS):
        vals = []
        for calib in CALIBS:
            if m == "SimSelect-LOQ":
                s = data.get(f"simselect_{calib}", {}).get("hard", {})
            else:
                s = data["baselines_hard"][calib][m]
            he = s.get("humaneval_plus")
            vals.append(gap(he, fp_he))
        ax.bar(x + (i - 1.5) * width, [v if v is not None else 0 for v in vals],
               width, label=m, color=COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CALIBS])
    ax.set_ylabel("HumanEval Plus gap vs FP (%)")
    ax.set_title("SimSelect-LOQ vs baselines — HumanEval Plus (lower is better)")
    ax.axhline(0, color="k", linewidth=0.6)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gap_comparison_hard.png", dpi=140)
    plt.close(fig)
    print(f"Saved {FIG_DIR / 'gap_comparison_hard.png'}")


if __name__ == "__main__":
    main()
