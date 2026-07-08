#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the 20260323-v2 data-free calibration study.")
    parser.add_argument("--gradient-root", required=True, help="Output root of compute_all_block_gradients.py")
    parser.add_argument("--selection-dir", required=True, help="Output dir of build_generated_calibration_sets.py")
    parser.add_argument("--external-eval", required=True, help="JSON from v2 evaluate_external_lm_tasks.py")
    parser.add_argument("--baseline-external-eval", required=True, help="JSON from 20260323 evaluate_external_lm_tasks.py")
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
    baseline_external_eval = json.loads(Path(args.baseline_external_eval).read_text(encoding="utf-8"))

    dataset_name = list(overview["datasets"].keys())[0]
    dataset_summary = overview["datasets"][dataset_name]
    block_labels = [name.split(".")[-1] for name in overview["block_names"]]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    ax.plot(block_labels, dataset_summary["mean_log_response_per_block"], marker="o", linewidth=1.8)
    ax.set_xlabel("Decoder block")
    ax.set_ylabel("Mean log gradient strength")
    ax.set_title("Self-generated candidate pool layerwise profile")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_dir / "self_gen_block_profile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=160)
    ax.scatter(
        [row["pool_center_score"] for row in candidate_scores],
        [row["sequence_logprob_mean"] for row in candidate_scores],
        s=22,
        alpha=0.72,
        color="#4c78a8",
    )
    ax.set_xlabel("Pool-center score")
    ax.set_ylabel("Sequence mean log-probability")
    ax.set_title("Generated pool: gradient typicality vs model likelihood")
    fig.tight_layout()
    fig.savefig(out_dir / "pool_center_vs_logprob.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=160)
    ax.scatter(
        [row["guided_score"] for row in candidate_scores],
        [row["prior_free_score"] for row in candidate_scores],
        s=22,
        alpha=0.72,
        color="#dd8452",
    )
    ax.set_xlabel("Guided score")
    ax.set_ylabel("Prior-free score")
    ax.set_title("Generated candidates ranked by two data-free criteria")
    fig.tight_layout()
    fig.savefig(out_dir / "guided_vs_priorfree_scatter.png")
    plt.close(fig)

    task_names = external_eval["tasks"]
    model_names = list(external_eval["results"].keys())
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
        "Data-free models: relative gap vs FP",
        out_dir / "datafree_relative_gap_heatmap.png",
        "coolwarm",
    )

    baseline_results = baseline_external_eval["results"]
    compare_models = ["fp", "pool_center", "gsm8k", "mmlu", "self_guided", "self_prior_free", "self_random"]
    label_to_payload = {
        "fp": baseline_results["fp"],
        "pool_center": baseline_results["pool_center"],
        "gsm8k": baseline_results["gsm8k"],
        "mmlu": baseline_results["mmlu"],
        "self_guided": external_eval["results"]["self_guided"],
        "self_prior_free": external_eval["results"]["self_prior_free"],
        "self_random": external_eval["results"]["self_random"],
    }
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=160)
    values = [label_to_payload[name]["mean_primary_score"] for name in compare_models]
    colors = ["#777777", "#4c78a8", "#72b7b2", "#54a24b", "#dd8452", "#c44e52", "#937860"]
    ax.bar(compare_models, values, color=colors)
    ax.set_ylabel("Mean external-task score")
    ax.set_title("Data-free generated calibration vs existing baselines")
    ax.tick_params(axis="x", rotation=25)
    for index, value in enumerate(values):
        ax.text(index, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "external_mean_score_comparison.png")
    plt.close(fig)

    diff_rows = []
    diff_labels = []
    for model_name in ["self_guided", "self_prior_free", "self_random"]:
        diff_rows.append(
            [
                external_eval["results"][model_name]["task_metrics"][task]["primary_score"]
                - baseline_results["pool_center"]["task_metrics"][task]["primary_score"]
                for task in task_names
            ]
        )
        diff_labels.append(f"{model_name}-minus-pool_center")
    plot_heatmap(
        np.asarray(diff_rows, dtype=np.float64),
        task_names,
        diff_labels,
        "Task gains relative to supervised pool-center baseline",
        out_dir / "task_gain_vs_poolcenter_heatmap.png",
        "coolwarm",
    )

    summary = {
        "generated_pool_summary": dataset_summary,
        "selection_summary": selection_summary,
        "external_eval": external_eval,
        "baseline_external_eval": {
            name: baseline_results[name]
            for name in ["fp", "pool_center", "wiki", "gsm8k", "mmlu", "humaneval", "gpqa", "prior_free"]
        },
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()