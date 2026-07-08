#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the 20260323 calibration gradient study.")
    parser.add_argument("--gradient-root", required=True, help="Output root of compute_all_block_gradients.py")
    parser.add_argument("--selection-dir", required=True, help="Output dir of build_gradient_selected_mixed_sets.py")
    parser.add_argument("--external-eval", required=True, help="JSON from evaluate_external_lm_tasks.py")
    parser.add_argument("--out-dir", required=True, help="Output directory for plots and summary json.")
    return parser.parse_args()


def plot_heatmap(matrix: np.ndarray, xlabels: list[str], ylabels: list[str], title: str, out_path: Path, cmap: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=160)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_yticklabels(ylabels)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    gradient_root = Path(args.gradient_root)
    selection_dir = Path(args.selection_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overview = json.loads((gradient_root / "gradient_overview.json").read_text(encoding="utf-8"))
    selection_summary = json.loads((selection_dir / "selection_summary.json").read_text(encoding="utf-8"))
    candidate_scores = json.loads((selection_dir / "candidate_scores.json").read_text(encoding="utf-8"))
    external_eval = json.loads(Path(args.external_eval).read_text(encoding="utf-8"))

    datasets = list(overview["datasets"].keys())
    block_names = overview["block_names"]
    block_labels = [name.split(".")[-1] for name in block_names]

    mean_log_strength = np.array(
        [overview["datasets"][name]["mean_log_response_per_block"] for name in datasets],
        dtype=np.float64,
    )
    response_cv = np.array(
        [overview["datasets"][name]["cv_response_per_block"] for name in datasets],
        dtype=np.float64,
    )
    mean_normalized = np.array(
        [overview["datasets"][name]["mean_normalized_response_per_block"] for name in datasets],
        dtype=np.float64,
    )
    mean_second_diff = np.array(
        [overview["datasets"][name]["mean_log_response_second_diff"] for name in datasets],
        dtype=np.float64,
    )

    plot_heatmap(
        mean_log_strength,
        block_labels,
        datasets,
        "Mean log block-input gradient strength",
        out_dir / "block_mean_log_strength_heatmap.png",
        "magma",
    )
    plot_heatmap(
        response_cv,
        block_labels,
        datasets,
        "Block-input gradient coefficient of variation",
        out_dir / "block_response_cv_heatmap.png",
        "viridis",
    )
    plot_heatmap(
        mean_normalized,
        block_labels,
        datasets,
        "Mean normalized block response",
        out_dir / "block_normalized_response_heatmap.png",
        "cividis",
    )
    plot_heatmap(
        mean_second_diff,
        block_labels[2:],
        datasets,
        "Mean second difference of log block response",
        out_dir / "block_second_difference_heatmap.png",
        "coolwarm",
    )

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    for dataset_name in datasets:
        ax.plot(
            block_labels,
            overview["datasets"][dataset_name]["mean_log_response_per_block"],
            marker="o",
            linewidth=1.8,
            label=dataset_name,
        )
    ax.set_ylabel("Mean log gradient strength")
    ax.set_xlabel("Decoder block")
    ax.set_title("Layerwise gradient propagation profile")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "block_profile_lines.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 5.4), dpi=160)
    pool_scores = np.array([row["pool_center_score"] for row in candidate_scores], dtype=np.float64)
    prior_scores = np.array([row["prior_free_score"] for row in candidate_scores], dtype=np.float64)
    colors = {
        "wiki": "#4c78a8",
        "gsm8k": "#f58518",
        "mmlu": "#54a24b",
        "humaneval": "#e45756",
        "gpqa": "#72b7b2",
    }
    for dataset_name in datasets:
        subset = [row for row in candidate_scores if row["dataset_name"] == dataset_name]
        ax.scatter(
            [row["pool_center_score"] for row in subset],
            [row["prior_free_score"] for row in subset],
            s=26,
            alpha=0.75,
            color=colors.get(dataset_name, None),
            label=dataset_name,
        )
    ax.set_xlabel("Pool-center score")
    ax.set_ylabel("Prior-free score")
    ax.set_title("Sample ranking by two gradient-response criteria")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "selection_score_scatter.png")
    plt.close(fig)

    model_names = list(external_eval["results"].keys())
    task_names = external_eval["tasks"]
    task_matrix = np.array(
        [
            [external_eval["results"][model_name]["task_metrics"][task_name]["relative_gap_vs_fp"] for task_name in task_names]
            for model_name in model_names
        ],
        dtype=np.float64,
    )
    plot_heatmap(
        task_matrix,
        task_names,
        model_names,
        "Relative gap vs FP on external tasks",
        out_dir / "external_task_relative_gap_heatmap.png",
        "coolwarm",
    )

    ranking = sorted(
        (
            {
                "model": model_name,
                "mean_primary_score": payload["mean_primary_score"],
                "mean_gap_vs_fp": payload["mean_gap_vs_fp"],
                "mean_relative_gap_vs_fp": payload["mean_relative_gap_vs_fp"],
            }
            for model_name, payload in external_eval["results"].items()
            if model_name != "fp"
        ),
        key=lambda row: row["mean_relative_gap_vs_fp"],
        reverse=True,
    )

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    labels = [row["model"] for row in ranking]
    values = [row["mean_relative_gap_vs_fp"] for row in ranking]
    colors_bar = ["#d95f02" if "prior_free" in label or "pool_center" in label else "#4c78a8" for label in labels]
    ax.bar(labels, values, color=colors_bar)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_ylabel("Mean relative gap vs FP")
    ax.set_title("External-task generalization ranking")
    ax.tick_params(axis="x", rotation=30)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.4f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "external_generalization_ranking.png")
    plt.close(fig)

    per_dataset_stats = {
        dataset_name: {
            "mean_total_input_grad_l2_sq": overview["datasets"][dataset_name]["mean_total_input_grad_l2_sq"],
            "mean_response_entropy_ratio": overview["datasets"][dataset_name]["mean_response_entropy_ratio"],
            "mean_effective_blocks_ratio": overview["datasets"][dataset_name]["mean_effective_blocks_ratio"],
            "mean_abs_log_second_diff": overview["datasets"][dataset_name]["mean_abs_log_second_diff"],
        }
        for dataset_name in datasets
    }

    selected_model_rows = {}
    for model_name, payload in external_eval["results"].items():
        selected_model_rows[model_name] = {
            "mean_primary_score": payload["mean_primary_score"],
            "mean_gap_vs_fp": payload["mean_gap_vs_fp"],
            "mean_relative_gap_vs_fp": payload["mean_relative_gap_vs_fp"],
            "task_metrics": {
                task_name: {
                    "primary_metric": payload["task_metrics"][task_name]["primary_metric"],
                    "primary_score": payload["task_metrics"][task_name]["primary_score"],
                    "gap_vs_fp": payload["task_metrics"][task_name]["gap_vs_fp"],
                    "relative_gap_vs_fp": payload["task_metrics"][task_name]["relative_gap_vs_fp"],
                }
                for task_name in task_names
            },
        }

    summary = {
        "datasets": datasets,
        "block_names": block_names,
        "per_dataset_stats": per_dataset_stats,
        "selection_summary": selection_summary,
        "external_eval": selected_model_rows,
        "external_ranking": ranking,
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()