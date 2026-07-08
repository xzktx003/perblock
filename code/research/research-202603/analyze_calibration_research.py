#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR / "figures"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_texts(path: Path) -> list[str]:
    texts: list[str] = []
    raw = path.read_text(encoding="utf-8")
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            text = row.get("text") or row.get("prompt")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
        elif isinstance(row, str) and row.strip():
            texts.append(row.strip())
    if texts:
        return texts

    data = json.loads(raw)
    if isinstance(data, list):
        for row in data:
            if isinstance(row, dict):
                text = row.get("text") or row.get("prompt")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
            elif isinstance(row, str) and row.strip():
                texts.append(row.strip())
    elif isinstance(data, dict):
        for key in ["data", "examples", "rows"]:
            values = data.get(key)
            if not isinstance(values, list):
                continue
            for row in values:
                if isinstance(row, dict):
                    text = row.get("text") or row.get("prompt")
                    if isinstance(text, str) and text.strip():
                        texts.append(text.strip())
                elif isinstance(row, str) and row.strip():
                    texts.append(row.strip())
    return texts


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


def normalized_entropy(counts: np.ndarray) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    if probs.size <= 1:
        return 0.0
    return float(-(probs * np.log(probs)).sum() / math.log(len(counts)))


def effective_coverage_from_entropy(entropy_ratio: float, num_bins: int) -> float:
    if num_bins <= 0:
        return 0.0
    return float(math.exp(entropy_ratio * math.log(num_bins)) / num_bins)


def effective_rank(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    power = singular_values ** 2
    power = power[power > 1e-12]
    if power.size == 0:
        return 0.0
    probs = power / power.sum()
    return float(np.exp(-(probs * np.log(probs)).sum()))


@dataclass
class SetMetrics:
    name: str
    num_texts: int
    avg_tokens: float
    distinct1: float
    distinct2: float
    mattr50: float
    semantic_pairwise_distance: float
    semantic_effective_rank: float
    prototype_entropy: float
    prototype_effective_coverage: float
    prototype_counts: list[int]


def build_text_sets() -> dict[str, list[str]]:
    return {
        "wiki": load_texts(ROOT / "research/calib_grad_study_20260322/data/wikitext2_train_calib_128_512.jsonl")[:128],
        "gsm8k": load_texts(ROOT / "calib_dataset_128samples_512seqlen/gsm8k_train_calib.json")[:128],
        "mmlu": load_texts(ROOT / "calib_dataset_128samples_512seqlen/mmlu_val_calib.json")[:128],
        "humaneval": load_texts(ROOT / "calib_dataset_128samples_512seqlen/humaneval_calib.json")[:128],
        "gpqa": load_texts(ROOT / "calib_dataset_128samples_512seqlen/gpqa_calib.json")[:128],
        "pool_center": load_texts(ROOT / "research/calib_grad_study_20260323/results/selected_sets/pool_center_mix128.jsonl")[:128],
        "prior_free": load_texts(ROOT / "research/calib_grad_study_20260323/results/selected_sets/prior_free_mix128.jsonl")[:128],
        "self_gen_pool": load_texts(ROOT / "research/calib_grad_study_20260323-v2/data/self_gen_pool_160x512.jsonl")[:160],
        "self_guided": load_texts(ROOT / "research/calib_grad_study_20260323-v2/results/selected_sets/self_guided_mix128.jsonl")[:128],
        "self_prior_free": load_texts(ROOT / "research/calib_grad_study_20260323-v2/results/selected_sets/self_prior_free_mix128.jsonl")[:128],
        "self_random": load_texts(ROOT / "research/calib_grad_study_20260323-v2/results/selected_sets/self_random_mix128.jsonl")[:128],
        "poe_full": load_texts(ROOT / "research/calib_grad_study_20260324/data/qwen3_06b_poe_full_128x512.jsonl")[:128],
    }


def build_text_metrics(text_sets: dict[str, list[str]]) -> dict[str, SetMetrics]:
    ordered_names = list(text_sets.keys())
    all_texts = [text for name in ordered_names for text in text_sets[name]]
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(all_texts)

    per_set_matrix: dict[str, np.ndarray] = {}
    start = 0
    for name in ordered_names:
        count = len(text_sets[name])
        per_set_matrix[name] = matrix[start:start + count].toarray()
        start += count

    prototype_names = ["wiki", "gsm8k", "mmlu", "humaneval", "gpqa"]
    prototypes = np.vstack([
        per_set_matrix[name].mean(axis=0) if len(per_set_matrix[name]) else np.zeros(matrix.shape[1], dtype=np.float64)
        for name in prototype_names
    ])
    prototype_norms = np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
    prototypes = prototypes / prototype_norms

    pool_selection = load_json(ROOT / "research/calib_grad_study_20260323/results/selected_sets/selection_summary.json")
    exact_pool_counts = pool_selection["strategies"]["pool_center"]["dataset_pick_counts"]

    results: dict[str, SetMetrics] = {}
    for name in ordered_names:
        texts = text_sets[name]
        dense = per_set_matrix[name]
        token_lengths = [len(tokenize(text)) for text in texts]
        normalized = dense / np.maximum(np.linalg.norm(dense, axis=1, keepdims=True), 1e-12)

        if len(normalized) >= 2:
            similarity = normalized @ normalized.T
            upper = similarity[np.triu_indices(len(normalized), k=1)]
            semantic_pairwise_distance = float(1.0 - upper.mean())
        else:
            semantic_pairwise_distance = 0.0

        semantic_rank = effective_rank(normalized)

        if name == "pool_center":
            prototype_counts = [
                int(exact_pool_counts[prototype_name]) for prototype_name in prototype_names
            ]
        elif name in prototype_names:
            prototype_counts = [0] * len(prototype_names)
            prototype_counts[prototype_names.index(name)] = len(texts)
        elif len(normalized):
            assignments = np.argmax(normalized @ prototypes.T, axis=1)
            prototype_counts = np.bincount(assignments, minlength=len(prototype_names)).astype(int).tolist()
        else:
            prototype_counts = [0] * len(prototype_names)

        entropy_ratio = normalized_entropy(np.asarray(prototype_counts, dtype=np.float64))
        results[name] = SetMetrics(
            name=name,
            num_texts=len(texts),
            avg_tokens=float(np.mean(token_lengths)) if token_lengths else 0.0,
            distinct1=distinct_n(texts, 1),
            distinct2=distinct_n(texts, 2),
            mattr50=moving_ttr(texts, 50),
            semantic_pairwise_distance=semantic_pairwise_distance,
            semantic_effective_rank=semantic_rank,
            prototype_entropy=entropy_ratio,
            prototype_effective_coverage=effective_coverage_from_entropy(entropy_ratio, len(prototype_names)),
            prototype_counts=prototype_counts,
        )
    return results


def build_progression_summary() -> dict[str, Any]:
    summary_20260322 = load_json(ROOT / "research/calib_grad_study_20260322/results/summary_with_poolmatch/summary_metrics.json")
    external_20260323 = load_json(ROOT / "research/calib_grad_study_20260323/results/external_eval/external_eval_full_limit20.json")
    external_20260323_v2 = load_json(ROOT / "research/calib_grad_study_20260323-v2/results/external_eval/external_eval_full_limit20.json")
    external_20260324 = load_json(ROOT / "research/calib_grad_study_20260324/results/qwen3_06b_eval_120.json")

    ce_gap_ranking = {
        row["name"]: row["mean_ce_gap_vs_fp"] for row in summary_20260322["quantized_model_ranking"]
    }

    external_scores = {
        "20260323": {
            name: payload["mean_primary_score"]
            for name, payload in external_20260323["results"].items()
            if isinstance(payload, dict) and "mean_primary_score" in payload
        },
        "20260323_v2": {
            name: payload["mean_primary_score"]
            for name, payload in external_20260323_v2["results"].items()
            if isinstance(payload, dict) and "mean_primary_score" in payload
        },
        "20260324": {
            name: payload["mean_primary_score"]
            for name, payload in external_20260324["results"].items()
            if isinstance(payload, dict) and "mean_primary_score" in payload
        },
    }

    return {
        "ce_gap_20260322": ce_gap_ranking,
        "external_scores": external_scores,
        "poolmatch_improvement_vs_best_single_domain": summary_20260322["closed_loop_validation"]["poolmatch"][
            "improvement_vs_best_single_domain"
        ],
        "poolmatch_relative_improvement_vs_best_single_domain": summary_20260322["closed_loop_validation"]["poolmatch"][
            "relative_improvement_vs_best_single_domain"
        ],
    }


def build_gradient_summary() -> dict[str, Any]:
    first_block_summary = load_json(ROOT / "research/calib_grad_study_20260322/results/summary_with_poolmatch/summary_metrics.json")
    all_block_summary = load_json(ROOT / "research/calib_grad_study_20260323/results/summary/summary_metrics.json")
    self_guided_selection = load_json(ROOT / "research/calib_grad_study_20260323-v2/results/selected_sets/selection_summary.json")
    token_guided_eval = load_json(ROOT / "research/calib_grad_study_20260324/results/qwen3_06b_eval_120.json")

    correlations = first_block_summary["correlations"]
    selected_rows = self_guided_selection["strategies"]["self_guided"]["selected"]

    return {
        "first_block_key_correlations": {
            key: value for key, value in correlations.items() if key in [
                "centroid_cosine_vs_mean_ce_gap",
                "strength_match_to_pool_vs_mean_ce_gap",
                "pool_matched_grad_robustness_vs_mean_ce_gap",
            ]
        },
        "all_block_dataset_stats": all_block_summary["per_dataset_stats"],
        "self_guided_selection_means": {
            "pool_center_score": float(np.mean([row["pool_center_score"] for row in selected_rows])),
            "guided_score": float(np.mean([row["guided_score"] for row in selected_rows])),
            "prior_free_score": float(np.mean([row["prior_free_score"] for row in selected_rows])),
            "total_strength": float(np.mean([row["total_strength"] for row in selected_rows])),
            "effective_blocks_ratio": float(np.mean([row["effective_blocks_ratio"] for row in selected_rows])),
        },
        "token_guided_mean_score": token_guided_eval["results"]["poe_full"]["mean_primary_score"],
        "token_guided_fp_mean_score": token_guided_eval["results"]["fp"]["mean_primary_score"],
    }


def save_progression_figure(progression: dict[str, Any]) -> None:
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=180)

    ce_gap_items = list(progression["ce_gap_20260322"].items())
    axes[0].bar([name for name, _ in ce_gap_items], [value for _, value in ce_gap_items], color="#507DBC")
    axes[0].set_title("20260322 Closed Loop CE Gap")
    axes[0].set_ylabel("Mean CE gap vs FP")
    axes[0].tick_params(axis="x", rotation=30)

    eval_items = progression["external_scores"]["20260323_v2"]
    ordered = [
        "fp", "wiki", "gsm8k", "mmlu", "humaneval", "gpqa", "pool_center", "prior_free",
        "self_guided", "self_prior_free", "self_random",
    ]
    axes[1].bar(ordered, [eval_items[name] for name in ordered], color=[
        "#4D4D4D", "#BEBADA", "#80B1D3", "#FDB462", "#FB8072", "#8DD3C7", "#1F78B4", "#A6CEE3",
        "#E31A1C", "#FF7F00", "#6A3D9A",
    ])
    axes[1].set_title("20260323-v2 External Mean Score")
    axes[1].set_ylabel("Mean sampled-task score")
    axes[1].tick_params(axis="x", rotation=35)

    axes[2].bar(["fp", "poe_full"], [
        progression["external_scores"]["20260324"]["fp"],
        progression["external_scores"]["20260324"]["poe_full"],
    ], color=["#4D4D4D", "#D95F02"])
    axes[2].set_title("20260324 Token Guidance")
    axes[2].set_ylabel("Mean sampled-task score")
    axes[2].text(0.5, 0.02, "limit=120, not directly comparable to 20260323-v2", transform=axes[2].transAxes,
                 ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "closed_loop_progression.png")
    plt.close(fig)


def save_diversity_heatmap(metrics: dict[str, SetMetrics]) -> None:
    order = [
        "wiki", "gsm8k", "mmlu", "humaneval", "gpqa",
        "pool_center", "prior_free", "self_gen_pool", "self_guided", "self_prior_free", "self_random", "poe_full",
    ]
    labels = {
        "wiki": "Wiki",
        "gsm8k": "GSM8K",
        "mmlu": "MMLU",
        "humaneval": "HumanEval",
        "gpqa": "GPQA",
        "pool_center": "Pool-Center",
        "prior_free": "Prior-Free",
        "self_gen_pool": "Self-Gen Pool",
        "self_guided": "Self-Guided",
        "self_prior_free": "Self Prior-Free",
        "self_random": "Self-Random",
        "poe_full": "PoE-Full",
    }
    metric_names = [
        ("prototype_entropy", "Prototype Entropy"),
        ("prototype_effective_coverage", "Effective Coverage"),
        ("semantic_pairwise_distance", "Semantic Spread"),
        ("semantic_effective_rank", "Semantic Rank"),
        ("distinct2", "Distinct-2"),
        ("mattr50", "MATTR-50"),
    ]
    table = np.asarray([
        [getattr(metrics[name], key) for key, _ in metric_names] for name in order
    ], dtype=np.float64)
    mins = table.min(axis=0, keepdims=True)
    maxs = table.max(axis=0, keepdims=True)
    normalized = (table - mins) / np.maximum(maxs - mins, 1e-12)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    sns.heatmap(
        normalized,
        annot=np.round(table, 3),
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=[label for _, label in metric_names],
        yticklabels=[labels[name] for name in order],
        cbar_kws={"label": "Min-max normalized score"},
        ax=ax,
    )
    ax.set_title("Calibration Set Diversity Metrics")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "diversity_metric_heatmap.png")
    plt.close(fig)


def save_prototype_assignment_figure(metrics: dict[str, SetMetrics]) -> None:
    prototype_labels = ["Wiki", "GSM8K", "MMLU", "HumanEval", "GPQA"]
    focus_names = ["wiki", "pool_center", "self_gen_pool", "self_guided", "self_random", "poe_full"]
    display = {
        "wiki": "Wiki",
        "pool_center": "Pool-Center",
        "self_gen_pool": "Self-Gen Pool",
        "self_guided": "Self-Guided",
        "self_random": "Self-Random",
        "poe_full": "PoE-Full",
    }
    palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    left = np.zeros(len(focus_names), dtype=np.float64)
    matrix = np.asarray([metrics[name].prototype_counts for name in focus_names], dtype=np.float64)
    matrix = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1e-12)
    for index, label in enumerate(prototype_labels):
        ax.barh(
            [display[name] for name in focus_names],
            matrix[:, index],
            left=left,
            color=palette[index],
            label=label,
        )
        left += matrix[:, index]
    ax.set_xlim(0, 1)
    ax.set_xlabel("Prototype assignment ratio")
    ax.set_title("Prototype Coverage Across Calibration Sets")
    ax.legend(loc="lower right", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "prototype_assignment_stacked.png")
    plt.close(fig)


def save_diversity_generalization_figure(metrics: dict[str, SetMetrics], progression: dict[str, Any]) -> None:
    scores = progression["external_scores"]["20260323_v2"]
    points = ["wiki", "gsm8k", "mmlu", "humaneval", "gpqa", "pool_center", "prior_free", "self_guided", "self_prior_free", "self_random"]
    point_metrics = {
        "wiki": metrics["wiki"],
        "gsm8k": metrics["gsm8k"],
        "mmlu": metrics["mmlu"],
        "humaneval": metrics["humaneval"],
        "gpqa": metrics["gpqa"],
        "pool_center": metrics["pool_center"],
        "prior_free": metrics["prior_free"],
        "self_guided": metrics["self_guided"],
        "self_prior_free": metrics["self_prior_free"],
        "self_random": metrics["self_random"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=180)
    for name in points:
        payload = point_metrics[name]
        color = "#D62728" if name == "self_guided" else "#4C78A8"
        axes[0].scatter(payload.prototype_entropy, scores[name], s=80, color=color, alpha=0.9)
        axes[0].text(payload.prototype_entropy + 0.005, scores[name] + 0.001, name, fontsize=8)
        axes[1].scatter(payload.semantic_pairwise_distance, scores[name], s=80, color=color, alpha=0.9)
        axes[1].text(payload.semantic_pairwise_distance + 0.003, scores[name] + 0.001, name, fontsize=8)
    axes[0].set_xlabel("Prototype entropy")
    axes[0].set_ylabel("Mean sampled-task score")
    axes[0].set_title("Coverage breadth vs quantized generalization")
    axes[1].set_xlabel("Semantic pairwise distance")
    axes[1].set_ylabel("Mean sampled-task score")
    axes[1].set_title("Semantic spread vs quantized generalization")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "diversity_vs_generalization.png")
    plt.close(fig)


def build_summary_payload(metrics: dict[str, SetMetrics], progression: dict[str, Any], gradient: dict[str, Any]) -> dict[str, Any]:
    return {
        "text_metrics": {
            name: {
                "num_texts": payload.num_texts,
                "avg_tokens": payload.avg_tokens,
                "distinct1": payload.distinct1,
                "distinct2": payload.distinct2,
                "mattr50": payload.mattr50,
                "semantic_pairwise_distance": payload.semantic_pairwise_distance,
                "semantic_effective_rank": payload.semantic_effective_rank,
                "prototype_entropy": payload.prototype_entropy,
                "prototype_effective_coverage": payload.prototype_effective_coverage,
                "prototype_counts": payload.prototype_counts,
            }
            for name, payload in metrics.items()
        },
        "progression": progression,
        "gradient_summary": gradient,
        "core_claims": {
            "poolmatch_mean_ce_gap_vs_fp": progression["ce_gap_20260322"]["poolmatch"],
            "pool_center_mean_score": progression["external_scores"]["20260323_v2"]["pool_center"],
            "self_guided_mean_score": progression["external_scores"]["20260323_v2"]["self_guided"],
            "self_random_mean_score": progression["external_scores"]["20260323_v2"]["self_random"],
            "fp_mean_score_v2": progression["external_scores"]["20260323_v2"]["fp"],
            "poe_full_mean_score": progression["external_scores"]["20260324"]["poe_full"],
            "self_guided_prototype_entropy": metrics["self_guided"].prototype_entropy,
            "self_gen_pool_prototype_entropy": metrics["self_gen_pool"].prototype_entropy,
            "pool_center_prototype_entropy": metrics["pool_center"].prototype_entropy,
        },
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    text_sets = build_text_sets()
    metrics = build_text_metrics(text_sets)
    progression = build_progression_summary()
    gradient = build_gradient_summary()

    save_progression_figure(progression)
    save_diversity_heatmap(metrics)
    save_prototype_assignment_figure(metrics)
    save_diversity_generalization_figure(metrics, progression)

    summary = build_summary_payload(metrics, progression, gradient)
    (OUT_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()