#!/usr/bin/env python3
"""Plot actual evaluation results comparison (research_0612)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BIT4 = ROOT / "results" / "qwen3_8b" / "bit4"
REF_0609 = ROOT.parent / "research_0609" / "results" / "qwen3_8b"
BIASED_CALIB_EVAL = (
    ROOT.parent.parent
    / "research/research_0528/exp1_biased_calib/results/qwen3_8b/bit4/eval.json"
)

TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]


def load_calib_mse_scores(ref_key: str) -> dict[str, float]:
    if not BIASED_CALIB_EVAL.exists():
        return {}
    data = json.loads(BIASED_CALIB_EVAL.read_text())
    tm = data.get("results", {}).get(ref_key, {}).get("task_metrics", {})
    return {t: info["primary_score"] for t, info in tm.items() if t in TASKS}


def load_model_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    for key, val in data.get("results", {}).items():
        if key == "fp":
            continue
        if "task_metrics" in val:
            return {t: info["primary_score"] for t, info in val["task_metrics"].items()}
    return {}


def plot_gap_comparison():
    """Bar chart showing gap vs FP for each method on available tasks."""
    # Load FP
    fp_data = json.loads((REF_0609 / "fp_eval.json").read_text())
    fp = {t: fp_data["results"]["fp"]["task_metrics"][t]["primary_score"]
          for t in fp_data["results"]["fp"]["task_metrics"] if t in TASKS}

    # Load all available results
    methods = {}
    methods["W4-MSE"] = load_model_scores(REF_0609 / "bit4" / "eval.partial.w4_mse.json")
    methods["LOQ"] = load_model_scores(REF_0609 / "bit4" / "eval.partial.w4_loq_loq_huber_last_band.json")
    methods["LALW"] = load_model_scores(BIT4 / "eval.lalw_pile.json")
    methods["ALS"] = load_model_scores(BIT4 / "eval.als_pile.json")
    methods["LALW+ALS"] = load_model_scores(BIT4 / "eval.lalw_als_pile.json")

    # Remove empty methods
    methods = {k: v for k, v in methods.items() if v}

    # Find common tasks
    common_tasks = [t for t in TASKS if all(t in m for m in methods.values())]
    if not common_tasks:
        common_tasks = [t for t in ["agieval", "mmlu", "gsm8k"]
                       if all(t in m for m in methods.values())]

    if not common_tasks:
        print("Not enough common tasks to plot. Available:")
        for m, s in methods.items():
            print(f"  {m}: {list(s.keys())}")
        return

    # Plot gap vs FP
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(common_tasks))
    width = 0.8 / len(methods)
    colors = {"W4-MSE": "#e74c3c", "LOQ": "#7f8c8d", "LALW": "#2980b9",
              "ALS": "#8e44ad", "LALW+ALS": "#27ae60"}

    for i, (name, scores) in enumerate(methods.items()):
        gaps = [(fp[t] - scores[t]) * 100 for t in common_tasks]
        bars = ax.bar(x + i * width - 0.4 + width/2, gaps, width,
                     label=name, color=colors.get(name, "#333"), alpha=0.8)

    ax.set_xlabel("Task")
    ax.set_ylabel("Gap vs FP (%)")
    ax.set_title("Pile-10k Calibration: Quantization Gap (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(common_tasks)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    out_path = FIG / "eval_gap_comparison_pile.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


def plot_arabic_comparison():
    """Compare Arabic calibration results (data shift scenario)."""
    fp_data = json.loads((REF_0609 / "fp_eval.json").read_text())
    fp = {t: fp_data["results"]["fp"]["task_metrics"][t]["primary_score"]
          for t in fp_data["results"]["fp"]["task_metrics"] if t in TASKS}

    methods = {}
    methods["W4-MSE"] = load_calib_mse_scores("w4_arabic_mse")
    methods["LOQ"] = load_model_scores(REF_0609 / "bit4" / "eval.partial.w4_loq_arabic_loq_huber_last_band.json")
    methods["LALW"] = load_model_scores(BIT4 / "eval.lalw_arabic.json")
    methods["ALS"] = load_model_scores(BIT4 / "eval.als_arabic.json")
    methods["LALW+ALS"] = load_model_scores(BIT4 / "eval.lalw_als_arabic.json")

    # Also try priority results
    for name, fname in [("LALW", "lalw_arabic"), ("ALS", "als_arabic"), ("LALW+ALS", "lalw_als_arabic")]:
        if name not in methods or not methods[name]:
            s = load_model_scores(BIT4 / f"eval.{fname}.priority.json")
            if s:
                methods[name] = s

    methods = {k: v for k, v in methods.items() if v}
    common_tasks = [t for t in TASKS if all(t in m for m in methods.values())]
    if not common_tasks:
        common_tasks = [t for t in ["agieval", "mmlu", "gsm8k"]
                       if all(t in m for m in methods.values())]
    if not common_tasks:
        print("No common Arabic tasks to plot yet.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(common_tasks))
    width = 0.8 / len(methods)
    colors = {"W4-MSE": "#e74c3c", "LOQ": "#7f8c8d", "LALW": "#2980b9",
              "ALS": "#8e44ad", "LALW+ALS": "#27ae60"}

    for i, (name, scores) in enumerate(methods.items()):
        gaps = [(fp[t] - scores[t]) * 100 for t in common_tasks]
        ax.bar(x + i * width - 0.4 + width/2, gaps, width,
               label=name, color=colors.get(name, "#333"), alpha=0.8)

    ax.set_xlabel("Task")
    ax.set_ylabel("Gap vs FP (%)")
    ax.set_title("Arabic Calibration (Data Shift): Quantization Gap (lower is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(common_tasks)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    out_path = FIG / "eval_gap_comparison_arabic.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    plot_gap_comparison()
    plot_arabic_comparison()
