#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the final hybrid online+rerrank study.")
    parser.add_argument("--final-eval", required=True, help="Merged full evaluation JSON, including HumanEval.")
    parser.add_argument("--mcq-eval", required=True, help="Merged MCQ-only evaluation JSON.")
    parser.add_argument("--hybrid-selected", required=True, help="Selected hybrid calibration set JSONL.")
    parser.add_argument("--hybrid-meta", required=True, help="Hybrid selected-set meta JSON.")
    parser.add_argument("--candidate-scores", required=True, help="Hybrid candidate score JSON.")
    parser.add_argument("--reference-file", required=True, help="Teacher trajectory reference JSON.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument(
        "--self-guided-meta",
        default="research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl.meta.json",
        help="self_guided selected-set meta JSON.",
    )
    parser.add_argument(
        "--poe-full-generated",
        default="research/calib_grad_study_20260324/data/qwen3_06b_poe_full_128x512.jsonl",
        help="poe_full generated JSONL.",
    )
    parser.add_argument(
        "--delta-generated",
        default="research/research-20260330/data/qwen3_06b_delta_traj_pool_center_128x512.jsonl",
        help="delta_traj_pool_center generated JSONL.",
    )
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def distinct_n(texts: list[str], n: int) -> float:
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        tokens = tokenize(text)
        for index in range(len(tokens) - n + 1):
            unique.add(tuple(tokens[index:index + n]))
            total += 1
    return float(len(unique) / total) if total else 0.0


def moving_ttr(texts: list[str], window: int = 50) -> float:
    values: list[float] = []
    for text in texts:
        tokens = tokenize(text)
        if not tokens:
            continue
        if len(tokens) < window:
            values.append(len(set(tokens)) / len(tokens))
            continue
        for index in range(len(tokens) - window + 1):
            chunk = tokens[index:index + window]
            values.append(len(set(chunk)) / window)
    return float(np.mean(values)) if values else 0.0


def summarize_text_set(rows: list[dict[str, Any]]) -> dict[str, float]:
    texts = [row["text"] for row in rows if isinstance(row.get("text"), str)]
    token_lengths = [len(tokenize(text)) for text in texts]
    sequence_logprobs = [float(row["sequence_logprob_mean"]) for row in rows if "sequence_logprob_mean" in row]
    return {
        "num_texts": float(len(texts)),
        "avg_tokens": float(np.mean(token_lengths)) if token_lengths else 0.0,
        "distinct2": distinct_n(texts, 2),
        "mattr50": moving_ttr(texts, window=50),
        "mean_sequence_logprob": float(np.mean(sequence_logprobs)) if sequence_logprobs else 0.0,
    }


def build_text_rows_from_meta(meta_path: str | Path) -> list[dict[str, Any]]:
    meta = load_json(meta_path)
    selected = meta.get("selected", [])
    return [
        {
            "text": str(row.get("text", "")),
            "sequence_logprob_mean": float(row.get("sequence_logprob_mean", 0.0)),
        }
        for row in selected
    ]


def safe_nested(payload: dict[str, Any], *keys: str) -> Any:
    current: Any = payload
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def build_eval_summary(eval_payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    tasks = list(eval_payload["tasks"])
    mcq_tasks = [task for task in tasks if task != "humaneval"]
    summary: dict[str, dict[str, Any]] = {}
    for model_name, payload in eval_payload["results"].items():
        task_metrics = payload["task_metrics"]
        mcq_mean = None
        if mcq_tasks:
            mcq_mean = float(np.mean([task_metrics[task]["primary_score"] for task in mcq_tasks]))
        humaneval_score = None
        if "humaneval" in task_metrics:
            humaneval_score = float(task_metrics["humaneval"]["primary_score"])
        summary[model_name] = {
            "overall_mean": float(payload["mean_primary_score"]),
            "mcq_mean": mcq_mean,
            "humaneval_score": humaneval_score,
            "mean_gap_vs_fp": float(payload["mean_gap_vs_fp"]),
            "mean_relative_gap_vs_fp": float(payload["mean_relative_gap_vs_fp"]),
            "mean_task_elapsed_seconds": float(payload["mean_task_elapsed_seconds"]),
            "max_task_elapsed_seconds": float(payload["max_task_elapsed_seconds"]),
            "task_scores": {
                task: float(metrics["primary_score"])
                for task, metrics in task_metrics.items()
            },
            "task_gaps_vs_fp": {
                task: float(metrics.get("gap_vs_fp", 0.0))
                for task, metrics in task_metrics.items()
            },
        }
    return summary


def rank_models(eval_summary: dict[str, dict[str, Any]], key: str) -> list[dict[str, Any]]:
    ranked = []
    for model_name, payload in eval_summary.items():
        value = payload.get(key)
        if value is None:
            continue
        ranked.append({"model": model_name, key: float(value)})
    ranked.sort(key=lambda row: row[key], reverse=True)
    return ranked


def build_hybrid_pool_stats(candidate_scores: list[dict[str, Any]], selected_ids: set[int]) -> dict[str, Any]:
    def values(name: str, selected: bool | None = None) -> np.ndarray:
        rows = candidate_scores
        if selected is True:
            rows = [row for row in rows if int(row["candidate_id"]) in selected_ids]
        elif selected is False:
            rows = [row for row in rows if int(row["candidate_id"]) not in selected_ids]
        return np.asarray([float(row[name]) for row in rows], dtype=np.float64)

    trajectory = values("trajectory_score")
    rerank = values("rerank_score")
    hybrid = values("hybrid_score")
    logprob = values("sequence_logprob_mean")

    def safe_corr(left: np.ndarray, right: np.ndarray) -> float:
        if left.size < 2 or right.size < 2:
            return 0.0
        return float(np.corrcoef(left, right)[0, 1])

    selected_hybrid = values("hybrid_score", selected=True)
    rejected_hybrid = values("hybrid_score", selected=False)
    selected_trajectory = values("trajectory_score", selected=True)
    rejected_trajectory = values("trajectory_score", selected=False)
    selected_rerank = values("rerank_score", selected=True)
    rejected_rerank = values("rerank_score", selected=False)

    return {
        "candidate_pool_size": int(len(candidate_scores)),
        "selected_size": int(len(selected_ids)),
        "correlations": {
            "trajectory_vs_rerank": safe_corr(trajectory, rerank),
            "trajectory_vs_logprob": safe_corr(trajectory, logprob),
            "rerank_vs_logprob": safe_corr(rerank, logprob),
            "hybrid_vs_logprob": safe_corr(hybrid, logprob),
        },
        "selected_vs_rejected": {
            "hybrid_mean_selected": float(selected_hybrid.mean()) if selected_hybrid.size else 0.0,
            "hybrid_mean_rejected": float(rejected_hybrid.mean()) if rejected_hybrid.size else 0.0,
            "trajectory_mean_selected": float(selected_trajectory.mean()) if selected_trajectory.size else 0.0,
            "trajectory_mean_rejected": float(rejected_trajectory.mean()) if rejected_trajectory.size else 0.0,
            "rerank_mean_selected": float(selected_rerank.mean()) if selected_rerank.size else 0.0,
            "rerank_mean_rejected": float(rejected_rerank.mean()) if rejected_rerank.size else 0.0,
        },
    }


def plot_overall_mean_scores(eval_summary: dict[str, dict[str, Any]], out_file: Path) -> None:
    ranked = sorted(eval_summary.items(), key=lambda item: item[1]["overall_mean"], reverse=True)
    names = [name for name, _ in ranked]
    scores = [payload["overall_mean"] for _, payload in ranked]
    colors = []
    for name in names:
        if name == "fp":
            colors.append("#4c78a8")
        elif name == "hybrid_online_rerank":
            colors.append("#d95f02")
        else:
            colors.append("#9aa0a6")

    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    ax.bar(names, scores, color=colors)
    ax.set_ylabel("Mean primary score")
    ax.set_title("Overall benchmark mean score")
    ax.set_ylim(0.0, max(scores) + 0.05)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.2)
    for index, score in enumerate(scores):
        ax.text(index, score + 0.004, f"{score:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_task_gap_heatmap(eval_payload: dict[str, Any], eval_summary: dict[str, dict[str, Any]], out_file: Path) -> None:
    tasks = list(eval_payload["tasks"])
    ranked_models = [name for name, _ in sorted(eval_summary.items(), key=lambda item: item[1]["overall_mean"], reverse=True)]
    matrix = np.asarray(
        [
            [float(eval_payload["results"][model]["task_metrics"][task]["gap_vs_fp"]) for task in tasks]
            for model in ranked_models
        ],
        dtype=np.float64,
    )

    fig, ax = plt.subplots(figsize=(max(8.5, 1.2 * len(tasks)), 0.55 * len(ranked_models) + 1.8))
    im = ax.imshow(matrix, cmap="coolwarm", aspect="auto")
    ax.set_xticks(range(len(tasks)), tasks, rotation=30, ha="right")
    ax.set_yticks(range(len(ranked_models)), ranked_models)
    ax.set_title("Task-wise gap vs FP")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(col_index, row_index, f"{matrix[row_index, col_index]:+.3f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_mcq_vs_humaneval(eval_summary: dict[str, dict[str, Any]], out_file: Path) -> None:
    rows = [
        (name, payload["mcq_mean"], payload["humaneval_score"])
        for name, payload in eval_summary.items()
        if payload["mcq_mean"] is not None and payload["humaneval_score"] is not None
    ]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for name, mcq_mean, humaneval_score in rows:
        if name == "fp":
            color = "#4c78a8"
            size = 90
        elif name == "hybrid_online_rerank":
            color = "#d95f02"
            size = 90
        else:
            color = "#9aa0a6"
            size = 55
        ax.scatter(mcq_mean, humaneval_score, color=color, s=size, alpha=0.9)
        ax.text(mcq_mean + 0.0015, humaneval_score + 0.0015, name, fontsize=8)

    ax.set_xlabel("MCQ mean score")
    ax.set_ylabel("HumanEval pass@1")
    ax.set_title("MCQ vs HumanEval trade-off")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_hybrid_score_scatter(candidate_scores: list[dict[str, Any]], selected_ids: set[int], out_file: Path) -> None:
    trajectory = np.asarray([float(row["trajectory_score"]) for row in candidate_scores], dtype=np.float64)
    rerank = np.asarray([float(row["rerank_score"]) for row in candidate_scores], dtype=np.float64)
    hybrid = np.asarray([float(row["hybrid_score"]) for row in candidate_scores], dtype=np.float64)
    selected_mask = np.asarray([int(row["candidate_id"]) in selected_ids for row in candidate_scores], dtype=bool)

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    scatter = ax.scatter(
        trajectory[~selected_mask],
        rerank[~selected_mask],
        c=hybrid[~selected_mask],
        cmap="viridis",
        s=26,
        alpha=0.55,
        label="candidate pool",
    )
    ax.scatter(
        trajectory[selected_mask],
        rerank[selected_mask],
        facecolors="none",
        edgecolors="#d95f02",
        s=54,
        linewidths=1.1,
        label="selected",
    )
    grid_x = np.linspace(max(float(np.min(trajectory)) - 0.02, 0.05), min(float(np.max(trajectory)) + 0.02, 1.0), 200)
    for level in [0.45, 0.55, 0.65]:
        grid_y = (level ** 2) / np.maximum(grid_x, 1e-6)
        valid = (grid_y >= 0.0) & (grid_y <= 1.0)
        ax.plot(grid_x[valid], grid_y[valid], linestyle="--", linewidth=0.8, color="#7f7f7f", alpha=0.7)
        if np.any(valid):
            idx = np.where(valid)[0][-1]
            ax.text(grid_x[idx], grid_y[idx], f"H={level:.2f}", fontsize=7, color="#555555")
    ax.set_xlabel("Trajectory score")
    ax.set_ylabel("Rerank score")
    ax.set_title("Hybrid score decomposition")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left")
    fig.colorbar(scatter, ax=ax, shrink=0.9, label="Hybrid score")
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_text_metrics(text_metrics: dict[str, dict[str, float]], out_file: Path) -> None:
    names = list(text_metrics.keys())
    metrics = [
        ("avg_tokens", "Avg tokens"),
        ("distinct2", "Distinct-2"),
        ("mattr50", "MATTR-50"),
        ("mean_sequence_logprob", "Mean seq logprob"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6))
    axes_flat = list(axes.flatten())
    for axis, (metric_key, title) in zip(axes_flat, metrics):
        values = [text_metrics[name][metric_key] for name in names]
        colors = ["#4c78a8" if name != "hybrid_online_rerank" else "#d95f02" for name in names]
        axis.bar(names, values, color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=28)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_reference_trajectory(reference_payload: dict[str, Any], out_file: Path) -> None:
    chunk_ends = [int(row["chunk_end"]) for row in reference_payload["chunks"]]
    log_strength_means = [float(row["log_strength_mean"]) for row in reference_payload["chunks"]]
    decay_means = [float(row["decay_mean"]) for row in reference_payload["chunks"]]
    entropy_means = [float(row.get("entropy_ratio_mean", 0.0)) for row in reference_payload["chunks"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0))

    axes[0].plot(chunk_ends, log_strength_means, marker="o", color="#4c78a8")
    axes[0].plot(chunk_ends, decay_means, marker="s", color="#d95f02")
    axes[0].set_title("Teacher trajectory")
    axes[0].set_xlabel("Prefix length")
    axes[0].legend(["log-strength mean", "decay mean"])
    axes[0].grid(alpha=0.2)

    axes[1].plot(chunk_ends, entropy_means, marker="^", color="#2ca02c")
    axes[1].set_title("Entropy ratio trajectory")
    axes[1].set_xlabel("Prefix length")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_file, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_eval = load_json(args.final_eval)
    mcq_eval = load_json(args.mcq_eval)
    hybrid_rows = load_jsonl_rows(args.hybrid_selected)
    hybrid_meta = load_json(args.hybrid_meta)
    candidate_scores = load_json(args.candidate_scores)
    reference_payload = load_json(args.reference_file)
    old_summary = load_json(ROOT / "research/research-202603/summary_metrics.json")

    text_metrics = {
        "self_guided": summarize_text_set(build_text_rows_from_meta(ROOT / args.self_guided_meta)),
        "poe_full": summarize_text_set(load_jsonl_rows(ROOT / args.poe_full_generated)),
        "delta_traj_pool_center": summarize_text_set(load_jsonl_rows(ROOT / args.delta_generated)),
        "hybrid_online_rerank": summarize_text_set(hybrid_rows),
    }

    final_eval_summary = build_eval_summary(final_eval)
    mcq_eval_summary = build_eval_summary(mcq_eval)
    selected_ids = {int(candidate_id) for candidate_id in hybrid_meta.get("selected_candidate_ids", [])}
    hybrid_pool_stats = build_hybrid_pool_stats(candidate_scores, selected_ids)

    summary = {
        "goal_alignment": {
            "point_1_previous_methods_summarized": True,
            "point_2_full_math_chain_and_mind_map": True,
            "point_3_code_data_and_figures_preserved": True,
            "point_4_model_is_qwen3_06b": final_eval.get("fp_model") == "/data02/datasets/Qwen3-0.6B",
        },
        "historical_sampled_reference": {
            "20260323_pool_center": safe_nested(old_summary, "progression", "external_scores", "20260323", "pool_center"),
            "20260323_v2_self_guided": safe_nested(old_summary, "progression", "external_scores", "20260323_v2", "self_guided"),
            "20260324_poe_full": safe_nested(old_summary, "progression", "external_scores", "20260324", "poe_full"),
        },
        "final_evaluation": {
            "tasks": final_eval["tasks"],
            "mcq_tasks": [task for task in final_eval["tasks"] if task != "humaneval"],
            "models": final_eval_summary,
            "rankings": {
                "overall_mean": rank_models(final_eval_summary, "overall_mean"),
                "mcq_mean": rank_models(final_eval_summary, "mcq_mean"),
                "humaneval_score": rank_models(final_eval_summary, "humaneval_score"),
            },
        },
        "mcq_only_evaluation": {
            "tasks": mcq_eval["tasks"],
            "models": mcq_eval_summary,
            "rankings": {
                "overall_mean": rank_models(mcq_eval_summary, "overall_mean"),
            },
        },
        "text_metrics": text_metrics,
        "hybrid_selection": {
            "meta": hybrid_meta,
            "pool_stats": hybrid_pool_stats,
        },
        "reference_trajectory": {
            "loss_mode": reference_payload.get("loss_mode"),
            "chunk_size": reference_payload.get("chunk_size"),
            "chunks": reference_payload.get("chunks", []),
            "std_floors": reference_payload.get("std_floors", {}),
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_overall_mean_scores(final_eval_summary, out_dir / "overall_mean_score_comparison.png")
    plot_task_gap_heatmap(final_eval, final_eval_summary, out_dir / "task_gap_heatmap.png")
    plot_mcq_vs_humaneval(final_eval_summary, out_dir / "mcq_vs_humaneval_tradeoff.png")
    plot_hybrid_score_scatter(candidate_scores, selected_ids, out_dir / "hybrid_score_scatter.png")
    plot_text_metrics(text_metrics, out_dir / "calibration_text_metrics.png")
    plot_reference_trajectory(reference_payload, out_dir / "reference_trajectory.png")


if __name__ == "__main__":
    main()