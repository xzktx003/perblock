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
    parser = argparse.ArgumentParser(description="Summarize the teacher-free intrinsic equilibrium study.")
    parser.add_argument(
        "--historical-summary",
        default="research/research-20260330/results/final_summary/summary.json",
        help="Historical summary JSON from research-20260330.",
    )
    parser.add_argument("--new-eval", required=True, help="Merged evaluation JSON for the new method.")
    parser.add_argument("--selected-set", required=True, help="Selected final calibration set JSONL.")
    parser.add_argument("--selected-meta", required=True, help="Selected set meta JSON.")
    parser.add_argument("--candidate-scores", required=True, help="Candidate score JSON from final selection.")
    parser.add_argument("--reference-file", required=True, help="Self-bootstrap reference JSON.")
    parser.add_argument("--warmup-set", required=True, help="Warmup self-bootstrap JSONL.")
    parser.add_argument("--candidate-file", required=True, help="Online candidate pool JSONL.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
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
            unique.add(tuple(tokens[index : index + n]))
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
            chunk = tokens[index : index + window]
            values.append(len(set(chunk)) / window)
    return float(np.mean(values)) if values else 0.0


def summarize_text_set(rows: list[dict[str, Any]]) -> dict[str, float]:
    texts = [str(row.get("text", "")) for row in rows if isinstance(row.get("text"), str)]
    token_lengths = [len(tokenize(text)) for text in texts]
    sequence_logprobs = [float(row["sequence_logprob_mean"]) for row in rows if "sequence_logprob_mean" in row]
    typicality_gaps = [float(row["mean_typicality_gap"]) for row in rows if "mean_typicality_gap" in row]
    return {
        "num_texts": float(len(texts)),
        "avg_tokens": float(np.mean(token_lengths)) if token_lengths else 0.0,
        "distinct2": distinct_n(texts, 2),
        "mattr50": moving_ttr(texts, window=50),
        "mean_sequence_logprob": float(np.mean(sequence_logprobs)) if sequence_logprobs else 0.0,
        "mean_typicality_gap": float(np.mean(typicality_gaps)) if typicality_gaps else 0.0,
    }


def normalize_new_model(eval_payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    model_names = [name for name in eval_payload["results"] if name != "fp"]
    if len(model_names) != 1:
        raise RuntimeError(f"Expected exactly one non-fp model in new eval, got {model_names}")
    model_name = model_names[0]
    payload = eval_payload["results"][model_name]
    task_metrics = payload["task_metrics"]
    task_scores = {task_name: float(metrics["primary_score"]) for task_name, metrics in task_metrics.items()}
    task_gaps_vs_fp = {task_name: float(metrics["gap_vs_fp"]) for task_name, metrics in task_metrics.items()}
    mcq_tasks = [task_name for task_name in sorted(task_metrics) if task_name != "humaneval"]
    overall_mean = float(np.mean(list(task_scores.values())))
    mcq_mean = float(np.mean([task_scores[task_name] for task_name in mcq_tasks])) if mcq_tasks else 0.0
    humaneval_score = float(task_scores.get("humaneval", 0.0))
    return model_name, {
        "overall_mean": overall_mean,
        "mcq_mean": mcq_mean,
        "humaneval_score": humaneval_score,
        "mean_gap_vs_fp": float(payload["mean_gap_vs_fp"]),
        "mean_relative_gap_vs_fp": float(payload["mean_relative_gap_vs_fp"]),
        "mean_task_elapsed_seconds": float(payload["mean_task_elapsed_seconds"]),
        "max_task_elapsed_seconds": float(payload["max_task_elapsed_seconds"]),
        "task_scores": task_scores,
        "task_gaps_vs_fp": task_gaps_vs_fp,
    }


def save_bar_plot(models: dict[str, dict[str, Any]], out_path: Path) -> None:
    ordered = sorted(models.items(), key=lambda item: item[1]["overall_mean"], reverse=True)
    labels = [name for name, _ in ordered]
    values = [payload["overall_mean"] for _, payload in ordered]
    plt.figure(figsize=(11, 6))
    bars = plt.bar(labels, values, color=["#1f6feb" if label == "intrinsic_equilibrium_dopt" else "#9aa4b2" for label in labels])
    plt.ylabel("overall mean")
    plt.xticks(rotation=35, ha="right")
    plt.title("Overall Mean Score Comparison")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2.0, value + 0.002, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_tradeoff_plot(models: dict[str, dict[str, Any]], out_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    for name, payload in models.items():
        color = "#1f6feb" if name == "intrinsic_equilibrium_dopt" else "#6e7781"
        plt.scatter(payload["mcq_mean"], payload["humaneval_score"], s=80, color=color)
        plt.text(payload["mcq_mean"] + 0.001, payload["humaneval_score"] + 0.001, name, fontsize=9)
    plt.xlabel("mcq mean")
    plt.ylabel("HumanEval pass@1")
    plt.title("MCQ vs HumanEval Tradeoff")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_heatmap(models: dict[str, dict[str, Any]], out_path: Path) -> None:
    task_names = sorted(next(iter(models.values()))["task_gaps_vs_fp"].keys())
    ordered = sorted(models.items(), key=lambda item: item[1]["overall_mean"], reverse=True)
    matrix = np.asarray(
        [[payload["task_gaps_vs_fp"][task_name] for task_name in task_names] for _, payload in ordered],
        dtype=np.float64,
    )
    plt.figure(figsize=(10, 6))
    image = plt.imshow(matrix, cmap="coolwarm", aspect="auto")
    plt.colorbar(image, label="score gap vs fp")
    plt.xticks(range(len(task_names)), task_names, rotation=35, ha="right")
    plt.yticks(range(len(ordered)), [name for name, _ in ordered])
    plt.title("Task Gap Heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_candidate_scatter(candidate_payload: dict[str, Any], selected_ids: set[int], out_path: Path) -> None:
    candidates = candidate_payload["candidates"]
    x_values = [float(candidate["quality_score"]) for candidate in candidates]
    y_values = [float(candidate["sequence_logprob_mean"]) for candidate in candidates]
    colors = ["#1f6feb" if int(candidate["candidate_id"]) in selected_ids else "#b1bac4" for candidate in candidates]
    plt.figure(figsize=(8, 6))
    plt.scatter(x_values, y_values, c=colors, alpha=0.85)
    plt.xlabel("quality score")
    plt.ylabel("sequence logprob mean")
    plt.title("Candidate Quality vs Sequence Logprob")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_selection_trace(candidate_payload: dict[str, Any], out_path: Path) -> None:
    trace = candidate_payload["selection_trace"]
    steps = [int(row["selection_step"]) for row in trace]
    gains = [float(row["dopt_gain"]) for row in trace]
    scores = [float(row["selection_score"]) for row in trace]
    plt.figure(figsize=(9, 6))
    plt.plot(steps, gains, label="dopt gain", color="#1f6feb")
    plt.plot(steps, scores, label="selection score", color="#e36209")
    plt.xlabel("selection step")
    plt.ylabel("value")
    plt.title("Greedy Selection Trace")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_text_metrics_chart(text_stats: dict[str, dict[str, float]], out_path: Path) -> None:
    labels = list(text_stats.keys())
    metric_names = ["avg_tokens", "distinct2", "mattr50", "mean_sequence_logprob"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, metric_name in zip(axes.flat, metric_names):
        values = [text_stats[label][metric_name] for label in labels]
        axis.bar(labels, values, color=["#9aa4b2", "#7ee787", "#1f6feb"]) 
        axis.set_title(metric_name)
        axis.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    historical_summary = load_json(args.historical_summary)
    new_eval = load_json(args.new_eval)
    selected_rows = load_jsonl_rows(args.selected_set)
    selected_meta = load_json(args.selected_meta)
    candidate_payload = load_json(args.candidate_scores)
    reference_payload = load_json(args.reference_file)
    warmup_rows = load_jsonl_rows(args.warmup_set)
    candidate_rows = load_jsonl_rows(args.candidate_file)

    historical_models = historical_summary["final_evaluation"]["models"]
    new_model_name, new_model_payload = normalize_new_model(new_eval)

    comparison_methods = {
        "fp": historical_models["fp"],
        new_model_name: new_model_payload,
        "hybrid_online_rerank": historical_models.get("hybrid_online_rerank"),
        "mmlu": historical_models.get("mmlu"),
        "poe_full": historical_models.get("poe_full"),
        "self_guided": historical_models.get("self_guided"),
        "wikitext2": historical_models.get("wikitext2"),
        "gsm8k": historical_models.get("gsm8k"),
        "gpqa": historical_models.get("gpqa"),
        "delta_traj_pool_center": historical_models.get("delta_traj_pool_center"),
        "humaneval": historical_models.get("humaneval"),
    }
    comparison_methods = {name: payload for name, payload in comparison_methods.items() if payload is not None}

    requested_baselines = [
        "wikitext2",
        "mmlu",
        "humaneval",
        "gsm8k",
        "gpqa",
        "self_guided",
        "poe_full",
        "delta_traj_pool_center",
    ]
    requested_baseline_scores = {
        name: comparison_methods[name]["overall_mean"] for name in requested_baselines if name in comparison_methods
    }
    best_requested_baseline = max(requested_baseline_scores.items(), key=lambda item: item[1])
    best_non_fp_historical = max(
        ((name, payload["overall_mean"]) for name, payload in comparison_methods.items() if name != "fp" and name != new_model_name),
        key=lambda item: item[1],
    )
    ranking = [name for name, _ in sorted(comparison_methods.items(), key=lambda item: item[1]["overall_mean"], reverse=True)]

    warmup_stats = summarize_text_set(warmup_rows)
    candidate_stats = summarize_text_set(candidate_rows)
    selected_stats = summarize_text_set(selected_rows)
    text_stats = {
        "warmup": warmup_stats,
        "candidates": candidate_stats,
        "selected": selected_stats,
    }

    selected_ids = {int(row["candidate_id"]) for row in selected_rows if "candidate_id" in row}

    save_bar_plot(comparison_methods, out_dir / "overall_mean_score_comparison.png")
    save_tradeoff_plot(comparison_methods, out_dir / "mcq_vs_humaneval_tradeoff.png")
    save_heatmap(comparison_methods, out_dir / "task_gap_heatmap.png")
    save_candidate_scatter(candidate_payload, selected_ids, out_dir / "candidate_quality_logprob_scatter.png")
    save_selection_trace(candidate_payload, out_dir / "selection_trace.png")
    save_text_metrics_chart(text_stats, out_dir / "calibration_text_metrics.png")

    summary = {
        "historical_sampled_reference": historical_summary.get("historical_sampled_reference", {}),
        "new_method": {
            "name": new_model_name,
            "overall_mean": float(new_model_payload["overall_mean"]),
            "mcq_mean": float(new_model_payload["mcq_mean"]),
            "humaneval_score": float(new_model_payload["humaneval_score"]),
            "mean_gap_vs_fp": float(new_model_payload["mean_gap_vs_fp"]),
            "ranking_position": int(ranking.index(new_model_name) + 1),
        },
        "comparison": {
            "ranking": ranking,
            "best_requested_baseline": {
                "name": best_requested_baseline[0],
                "overall_mean": float(best_requested_baseline[1]),
            },
            "best_non_fp_historical": {
                "name": best_non_fp_historical[0],
                "overall_mean": float(best_non_fp_historical[1]),
            },
            "overall_gain_vs_requested_baselines": {
                name: float(new_model_payload["overall_mean"] - score) for name, score in requested_baseline_scores.items()
            },
            "overall_gain_vs_hybrid": float(
                new_model_payload["overall_mean"] - comparison_methods["hybrid_online_rerank"]["overall_mean"]
            ) if "hybrid_online_rerank" in comparison_methods else None,
        },
        "reference": {
            "num_samples": int(reference_payload["num_samples"]),
            "chunk_size": int(reference_payload["chunk_size"]),
            "chunks": reference_payload["chunks"],
        },
        "selection": {
            "selected_meta": selected_meta,
            "selection_trace_preview": candidate_payload["selection_trace"][:16],
        },
        "text_stats": text_stats,
        "final_evaluation": {
            "tasks": historical_summary["final_evaluation"]["tasks"],
            "models": comparison_methods,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()