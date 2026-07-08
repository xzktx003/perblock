#!/usr/bin/env python3
"""Generate visualization figures for the GEP research report.

Figures:
1. GEP score distribution across models (violin/box plots)
2. Layer-wise gradient strength heatmap
3. Calibration dataset comparison bar chart
4. GEP vs downstream accuracy scatter
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESEARCH_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = RESEARCH_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

COLORS = {
    "selfgen_gep": "#2196F3",
    "random": "#FF9800",
    "existing_mix4": "#4CAF50",
    "gpqa": "#9C27B0",
    "gsm8k": "#F44336",
    "humaneval": "#00BCD4",
    "mmlu": "#795548",
    "wikitext2": "#607D8B",
}


def load_pool_data(data_dir: Path, model_name: str) -> dict:
    """Load pool JSONL files for a model."""
    result = {}
    for fname in data_dir.iterdir():
        if fname.suffix == ".jsonl" and "pool" in fname.stem:
            records = []
            with fname.open() as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        records.append(rec)
            result[fname.stem] = records
    return result


def load_selected_data(data_dir: Path) -> dict:
    """Load selfgen_gep and random selected data."""
    result = {}
    for name in ["selfgen_gep_128x512", "random_128x512"]:
        fpath = data_dir / f"{name}.jsonl"
        if fpath.exists():
            with fpath.open() as f:
                result[name.replace("_128x512", "")] = [json.loads(l) for l in f if l.strip()]
    return result


def fig1_gep_distribution(models_data: dict, out_path: Path):
    """Box plot of GEP scores: selfgen_gep vs random for each model."""
    fig, axes = plt.subplots(1, len(models_data), figsize=(4 * len(models_data), 5), sharey=False)
    if len(models_data) == 1:
        axes = [axes]

    for ax, (model_name, data) in zip(axes, models_data.items()):
        selfgen_geps = [r.get("gep", 0) for r in data.get("selfgen_gep", [])]
        random_geps = [r.get("gep", 0) for r in data.get("random", [])]

        bp = ax.boxplot(
            [selfgen_geps, random_geps],
            labels=["GEP-Selected", "Random"],
            patch_artist=True,
            widths=0.6,
        )
        bp["boxes"][0].set_facecolor(COLORS["selfgen_gep"])
        bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor(COLORS["random"])
        bp["boxes"][1].set_alpha(0.7)

        ax.set_title(model_name)
        ax.set_ylabel("GEP Score")
        ax.grid(axis="y", alpha=0.3)

        # Add mean markers
        for i, vals in enumerate([selfgen_geps, random_geps]):
            if vals:
                mean_val = np.mean(vals)
                ax.plot(i + 1, mean_val, "D", color="red", markersize=6, zorder=5)

    fig.suptitle("GEP Score Distribution: Selected vs Random Samples", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def fig2_gep_components_scatter(models_data: dict, out_path: Path):
    """Scatter plot of GEP components: log(1+S) vs H_norm, colored by selection status."""
    n_models = len(models_data)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (model_name, data) in zip(axes, models_data.items()):
        for ds_name, records in data.items():
            log_s = [r.get("log_strength", 0) for r in records if "log_strength" in r]
            h_norm = [r.get("normalized_entropy", 0) for r in records if "normalized_entropy" in r]

            if log_s and h_norm:
                color = COLORS.get(ds_name, "gray")
                label = "GEP-Selected" if "selfgen" in ds_name else "Random"
                ax.scatter(log_s, h_norm, c=color, alpha=0.5, s=20, label=label)

        ax.set_xlabel("log(1 + S) [Gradient Strength]")
        ax.set_ylabel("H_norm [Entropy Uniformity]")
        ax.set_title(model_name)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("GEP Component Decomposition: Strength × Entropy", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def fig3_gep_histogram_overlay(models_data: dict, out_path: Path):
    """Overlaid histogram of GEP scores for selfgen_gep vs random."""
    fig, axes = plt.subplots(1, len(models_data), figsize=(4.5 * len(models_data), 4))
    if len(models_data) == 1:
        axes = [axes]

    for ax, (model_name, data) in zip(axes, models_data.items()):
        selfgen_geps = [r.get("gep", 0) for r in data.get("selfgen_gep", [])]
        random_geps = [r.get("gep", 0) for r in data.get("random", [])]

        bins = np.linspace(
            min(min(selfgen_geps, default=0), min(random_geps, default=0)),
            max(max(selfgen_geps, default=1), max(random_geps, default=1)),
            30,
        )

        ax.hist(selfgen_geps, bins=bins, alpha=0.6, color=COLORS["selfgen_gep"],
                label=f"GEP-Selected (μ={np.mean(selfgen_geps):.3f})", edgecolor="white")
        ax.hist(random_geps, bins=bins, alpha=0.6, color=COLORS["random"],
                label=f"Random (μ={np.mean(random_geps):.3f})", edgecolor="white")

        ax.set_xlabel("GEP Score")
        ax.set_ylabel("Count")
        ax.set_title(model_name)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("GEP Score Distribution: Selected vs Random", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def fig4_accuracy_bar_chart(results: dict, out_path: Path):
    """Multi-panel bar chart: one subplot per model, bars for each calibration dataset.

    Each dataset shows up to two bars (AutoRound, GPTQ). FP16 baseline shown as dashed line.
    """
    if not results:
        print("No results yet for accuracy bar chart")
        return

    MODEL_ORDER = ["Qwen3-0.6B", "Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B"]
    models = [m for m in MODEL_ORDER if m in results]
    if not models:
        return

    DS_ORDER = ["selfgen_gep", "random", "existing_mix4", "gpqa", "gsm8k", "humaneval", "mmlu", "wikitext2"]
    DS_LABELS = {
        "selfgen_gep": "GEP", "random": "Random", "existing_mix4": "Mix4",
        "gpqa": "GPQA", "gsm8k": "GSM8K", "humaneval": "HumanEval",
        "mmlu": "MMLU", "wikitext2": "WikiText2",
    }

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5.5), sharey=False)
    if n_models == 1:
        axes = [axes]

    for ax, model_name in zip(axes, models):
        mdata = results[model_name]
        datasets_present = [d for d in DS_ORDER if d in mdata and isinstance(mdata[d], dict)]
        if not datasets_present:
            ax.set_title(f"{model_name}\n(no results)")
            continue

        x = np.arange(len(datasets_present))
        has_gptq = any("gptq" in mdata[d] for d in datasets_present)
        width = 0.35 if has_gptq else 0.6

        ar_vals = [mdata[d].get("autoround", 0) for d in datasets_present]
        gptq_vals = [mdata[d].get("gptq", 0) for d in datasets_present] if has_gptq else []

        if has_gptq:
            ax.bar(x - width / 2, ar_vals, width * 0.9, label="AutoRound",
                   color=[COLORS.get(d, "gray") for d in datasets_present], alpha=0.85, edgecolor="white")
            ax.bar(x + width / 2, gptq_vals, width * 0.9, label="GPTQ",
                   color=[COLORS.get(d, "gray") for d in datasets_present], alpha=0.45,
                   edgecolor="white", hatch="//")
        else:
            ax.bar(x, ar_vals, width * 0.9, label="AutoRound",
                   color=[COLORS.get(d, "gray") for d in datasets_present], alpha=0.85, edgecolor="white")

        # FP16 baseline
        fp16 = mdata.get("fp16", None)
        if fp16 is not None:
            ax.axhline(fp16, color="black", linestyle="--", linewidth=1.5, label=f"FP16 ({fp16:.3f})")

        ax.set_xticks(x)
        ax.set_xticklabels([DS_LABELS.get(d, d) for d in datasets_present], rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Avg Accuracy")
        ax.set_title(model_name, fontsize=12, fontweight="bold")
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(axis="y", alpha=0.3)

        # Set y-axis range focused on the data
        all_vals = ar_vals + gptq_vals + ([fp16] if fp16 else [])
        all_vals = [v for v in all_vals if v > 0]
        if all_vals:
            ymin = max(0, min(all_vals) - 0.05)
            ymax = max(all_vals) + 0.02
            ax.set_ylim(ymin, ymax)

    fig.suptitle("W4A16 Quantization Accuracy by Calibration Dataset", fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def fig5_gep_vs_accuracy_scatter(models_data: dict, accuracy_data: dict, out_path: Path):
    """Scatter plot: mean GEP of calibration dataset vs downstream accuracy."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for model_name in models_data:
        data = models_data[model_name]
        acc = accuracy_data.get(model_name, {})

        for ds_name, records in data.items():
            if ds_name in acc:
                mean_gep = np.mean([r.get("gep", 0) for r in records])
                acc_val = acc[ds_name].get("autoround", 0)
                if acc_val > 0:
                    ax.scatter(mean_gep, acc_val,
                              color=COLORS.get(ds_name, "gray"),
                              marker="o", s=80, alpha=0.8,
                              label=f"{model_name}-{ds_name}")

    ax.set_xlabel("Mean GEP Score of Calibration Set")
    ax.set_ylabel("Average Downstream Accuracy")
    ax.set_title("Mean GEP vs Downstream Accuracy")
    ax.grid(alpha=0.3)

    # Deduplicate legend
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=7, ncol=2, loc="best")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def fig6_delta_heatmap(results: dict, out_path: Path):
    """Heatmap of accuracy delta vs FP16 for each (model, dataset, quantizer) combination."""
    MODEL_ORDER = ["Qwen3-0.6B", "Qwen3-4B", "Qwen3-8B", "Qwen3.5-9B"]
    DS_ORDER = ["selfgen_gep", "random", "existing_mix4", "gpqa", "gsm8k", "humaneval", "mmlu", "wikitext2"]
    DS_LABELS = {
        "selfgen_gep": "GEP", "random": "Random", "existing_mix4": "Mix4",
        "gpqa": "GPQA", "gsm8k": "GSM8K", "humaneval": "HumanEval",
        "mmlu": "MMLU", "wikitext2": "WikiText2",
    }

    models = [m for m in MODEL_ORDER if m in results]
    if not models:
        return

    # Build row labels and delta matrix
    row_labels = []
    delta_matrix = []
    for m in models:
        fp16 = results[m].get("fp16", 0)
        for ds in DS_ORDER:
            if ds not in results[m] or not isinstance(results[m][ds], dict):
                continue
            for quant in ["autoround", "gptq"]:
                val = results[m][ds].get(quant, None)
                if val is not None and val > 0:
                    delta = val - fp16
                    q_short = "AR" if quant == "autoround" else "GPTQ"
                    row_labels.append(f"{m} | {DS_LABELS.get(ds, ds)} {q_short}")
                    delta_matrix.append(delta)

    if not delta_matrix:
        return

    # Reshape into a matrix (models × datasets×quant)
    # For simplicity, use a single-column heatmap-like horizontal bar
    fig, ax = plt.subplots(figsize=(8, max(6, len(row_labels) * 0.3)))

    y = np.arange(len(row_labels))
    colors = ["#4CAF50" if d >= 0 else "#F44336" for d in delta_matrix]
    ax.barh(y, delta_matrix, color=colors, alpha=0.8, edgecolor="white", height=0.7)

    ax.set_yticks(y)
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_xlabel("ΔAccuracy vs FP16")
    ax.set_title("Quantization Accuracy Loss (W4A16 − FP16)", fontsize=13)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


def _parse_model_key(model_key: str) -> tuple[str | None, str | None]:
    """Parse a model key like 'selfgen_gep_autoround' into (dataset, quant_method).

    Returns (None, None) for unrecognised keys.
    """
    key = model_key.lower().strip()
    if key == "fp16":
        return ("fp16", "fp16")

    # Determine quant method suffix
    quant = None
    ds = key
    for suffix in ("_autoround", "_ar", "_gptq"):
        if key.endswith(suffix):
            quant = "gptq" if suffix == "_gptq" else "autoround"
            ds = key[: -len(suffix)]
            break
    if quant is None:
        return (None, None)

    # Map dataset aliases
    aliases = {
        "selfgen_gep": "selfgen_gep",
        "selfgen_gep_filtered": "selfgen_gep_filtered",
        "random_gen": "random",
        "random": "random",
        "existing_mix4": "existing_mix4",
        "gpqa": "gpqa",
        "gsm8k": "gsm8k",
        "humaneval": "humaneval",
        "mmlu": "mmlu",
        "wikitext2": "wikitext2",
    }
    ds = aliases.get(ds, ds)
    return (ds, quant)


def collect_eval_results(results_dir: Path) -> dict:
    """Collect all evaluation results into a structured dict.

    Returns::

        { "Qwen3-0.6B": { "fp16": 0.334, "selfgen_gep": {"autoround": 0.331, "gptq": 0.328}, ... }, ... }
    """
    results: dict = {}
    for eval_dir in sorted(results_dir.iterdir()):
        if not eval_dir.is_dir():
            continue

        # Check both eval_results.json and eval_gptq.json
        eval_files = [eval_dir / f for f in ("eval_results.json", "eval_gptq.json")
                      if (eval_dir / f).exists()]
        if not eval_files:
            continue

        name = eval_dir.name

        # Determine model from directory name
        if "06b" in name:
            model = "Qwen3-0.6B"
        elif "4b" in name:
            model = "Qwen3-4B"
        elif "5_9b" in name or ("9b" in name and "8b" not in name):
            model = "Qwen3.5-9B"
        elif "8b" in name:
            model = "Qwen3-8B"
        else:
            continue

        results.setdefault(model, {})

        for eval_file in eval_files:
            data = json.loads(eval_file.read_text())

            # Parse each model_key inside the eval file
            for model_key, model_data in data.get("results", {}).items():
                avg = model_data.get("overall_mean", 0)
                ds, quant = _parse_model_key(model_key)
                if ds is None:
                    continue
                if ds == "fp16":
                    results[model]["fp16"] = avg
                else:
                    results[model].setdefault(ds, {})[quant] = avg

    return results


def collect_eval_per_task(results_dir: Path) -> dict:
    """Collect per-task scores for all models.

    Returns::

        { "Qwen3-0.6B": { "selfgen_gep": {"autoround": {"arc_challenge": 0.33, ...}, "gptq": {...}}, ... } }
    """
    results: dict = {}
    for eval_dir in sorted(results_dir.iterdir()):
        if not eval_dir.is_dir():
            continue

        eval_files = [eval_dir / f for f in ("eval_results.json", "eval_gptq.json")
                      if (eval_dir / f).exists()]
        if not eval_files:
            continue

        name = eval_dir.name
        if "06b" in name:
            model = "Qwen3-0.6B"
        elif "4b" in name:
            model = "Qwen3-4B"
        elif "5_9b" in name or ("9b" in name and "8b" not in name):
            model = "Qwen3.5-9B"
        elif "8b" in name:
            model = "Qwen3-8B"
        else:
            continue

        results.setdefault(model, {})

        for eval_file in eval_files:
            data = json.loads(eval_file.read_text())

            for model_key, model_data in data.get("results", {}).items():
                ds, quant = _parse_model_key(model_key)
                if ds is None:
                    continue
                task_scores = {}
                for task_name, task_data in model_data.get("task_metrics", {}).items():
                    task_scores[task_name] = task_data.get("primary_score", 0)
                if ds == "fp16":
                    results[model]["fp16"] = {"fp16": task_scores}
                else:
                    results[model].setdefault(ds, {})[quant] = task_scores

    return results


def main():
    data_root = RESEARCH_ROOT / "data"
    results_dir = RESEARCH_ROOT / "results"

    # Load selected data for each model
    models_selected = {}
    for dirname, label in [("qwen3_06b", "Qwen3-0.6B"), ("qwen3_8b", "Qwen3-8B"),
                           ("qwen3_5_9b", "Qwen3.5-9B"), ("qwen3_4b", "Qwen3-4B")]:
        d = data_root / dirname
        if d.exists():
            sel = load_selected_data(d)
            if sel:
                models_selected[label] = sel

    # Load pool data for component analysis (has log_strength, normalized_entropy)
    models_pool_selected = {}
    for dirname, label in [("qwen3_06b", "Qwen3-0.6B"), ("qwen3_8b", "Qwen3-8B"),
                           ("qwen3_5_9b", "Qwen3.5-9B"), ("qwen3_4b", "Qwen3-4B")]:
        d = data_root / dirname
        if not d.exists():
            continue
        pool_recs = []  # all pool records
        for fname in d.iterdir():
            if fname.suffix == ".jsonl" and ("pool" in fname.stem):
                with fname.open() as f:
                    for line in f:
                        if line.strip():
                            rec = json.loads(line)
                            if "log_strength" in rec and "normalized_entropy" in rec:
                                pool_recs.append(rec)
        if not pool_recs:
            continue
        # Split into top-128 (selfgen_gep) and rest (random) by GEP
        pool_recs.sort(key=lambda r: r.get("gep", 0), reverse=True)
        n_sel = min(128, len(pool_recs) // 2)
        models_pool_selected[label] = {
            "selfgen_gep": pool_recs[:n_sel],
            "random": pool_recs[n_sel:],
        }

    # Figure 1: GEP distribution box plot
    if models_selected:
        fig1_gep_distribution(models_selected, FIG_DIR / "fig1_gep_distribution.png")

    # Figure 2: GEP components scatter (log_strength vs entropy)
    if models_pool_selected:
        fig2_gep_components_scatter(models_pool_selected, FIG_DIR / "fig2_gep_components.png")

    # Figure 3: GEP histogram overlay
    if models_selected:
        fig3_gep_histogram_overlay(models_selected, FIG_DIR / "fig3_gep_histogram.png")

    # Collect eval results
    eval_results = collect_eval_results(results_dir)
    print(f"\nCollected eval results for: {list(eval_results.keys())}")
    for model, data in eval_results.items():
        print(f"  {model}: {list(data.keys())}")

    # Figure 4: Accuracy bar chart (will be updated after experiments complete)
    if eval_results:
        fig4_accuracy_bar_chart(eval_results, FIG_DIR / "fig4_accuracy_comparison.png")

    # Figure 5: GEP vs accuracy scatter
    if eval_results and models_selected:
        fig5_gep_vs_accuracy_scatter(models_selected, eval_results, FIG_DIR / "fig5_gep_vs_accuracy.png")

    # Figure 6: Delta vs FP16 heatmap
    if eval_results:
        fig6_delta_heatmap(eval_results, FIG_DIR / "fig6_delta_heatmap.png")

    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
