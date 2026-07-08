#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = ROOT.parent / "research-20260406" / "results"
PROXY_ROOT = ROOT / "results" / "proxies"
FIG_ROOT = ROOT / "figures"
SUMMARY_ROOT = ROOT / "results" / "summary"
FIG_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY_ROOT.mkdir(parents=True, exist_ok=True)


MODEL_SPECS = {
    "qwen3_06b": {
        "display": "Qwen3-0.6B",
        "new_result": ROOT / "results" / "qwen3_06b_mmgdc" / "eval_results.json",
        "new_meta": ROOT / "data" / "qwen3_06b_mmgdc_128x512.jsonl.meta.json",
        "proxy": PROXY_ROOT / "qwen3_06b_proxy_metrics.json",
        "baseline_prefix": "qwen3_06b",
        "fp16": BASELINE_ROOT / "qwen3_06b_fp16" / "eval_results.json",
    },
    "qwen3_4b": {
        "display": "Qwen3-4B-Instruct-2507",
        "new_result": ROOT / "results" / "qwen3_4b_mmgdc" / "eval_results.json",
        "new_meta": ROOT / "data" / "qwen3_4b_mmgdc_128x512.jsonl.meta.json",
        "proxy": PROXY_ROOT / "qwen3_4b_proxy_metrics.json",
        "baseline_prefix": "qwen3_4b",
        "fp16": BASELINE_ROOT / "qwen3_4b_fp16" / "eval_results.json",
    },
    "qwen3_8b": {
        "display": "Qwen3-8B",
        "new_result": ROOT / "results" / "qwen3_8b_mmgdc" / "eval_results.json",
        "new_meta": ROOT / "data" / "qwen3_8b_mmgdc_128x512.jsonl.meta.json",
        "proxy": PROXY_ROOT / "qwen3_8b_proxy_metrics.json",
        "baseline_prefix": "qwen3_8b",
        "fp16": BASELINE_ROOT / "qwen3_8b_fp16" / "eval_results.json",
    },
    "qwen3_5_9b": {
        "display": "Qwen3.5-9B",
        "new_result": ROOT / "results" / "qwen3_5_9b_mmgdc" / "eval_results.json",
        "new_meta": ROOT / "data" / "qwen3_5_9b_mmgdc_128x512.jsonl.meta.json",
        "proxy": PROXY_ROOT / "qwen3_5_9b_proxy_metrics.json",
        "baseline_prefix": "qwen3_5_9b",
        "fp16": BASELINE_ROOT / "qwen3_5_9b_fp16" / "eval_results.json",
    },
}

METHOD_ORDER = [
    "mmgdc",
    "selfgen_gep",
    "random_gen",
    "existing_mix4",
    "gpqa",
    "gsm8k",
    "humaneval",
    "mmlu",
    "wikitext2",
]

METHOD_LABELS = {
    "mmgdc": "MMGDC",
    "selfgen_gep": "GEP",
    "random_gen": "Random",
    "existing_mix4": "Mix4",
    "gpqa": "GPQA",
    "gsm8k": "GSM8K",
    "humaneval": "HumanEval",
    "mmlu": "MMLU",
    "wikitext2": "WikiText2",
}

EVAL_OVERRIDES: dict[str, dict[str, dict[str, float]]] = {
    "qwen3_8b": {
        "existing_mix4": {
            "autoround": 0.6390,
            "gptq": 0.6197,
        }
    }
}

COLORS = {
    "mmgdc": "#0f766e",
    "selfgen_gep": "#2563eb",
    "random_gen": "#f59e0b",
    "existing_mix4": "#16a34a",
    "gpqa": "#7c3aed",
    "gsm8k": "#ef4444",
    "humaneval": "#0891b2",
    "mmlu": "#92400e",
    "wikitext2": "#475569",
}

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_fp16_score(path: Path) -> float | None:
    if not path.exists():
        return None
    data = load_json(path)
    values = [float(item["overall_mean"]) for item in data.get("results", {}).values()]
    return float(values[0]) if values else None


def load_eval_scores(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    data = load_json(path)
    output: dict[str, float] = {}
    for name, result in data.get("results", {}).items():
        key = "autoround"
        lname = name.lower()
        if "gptq" in lname:
            key = "gptq"
        output[key] = float(result["overall_mean"])
    return output or None


def mean_quant_score(scores: dict[str, float] | None) -> float | None:
    if not scores:
        return None
    values = [float(value) for value in scores.values()]
    return float(np.mean(values)) if values else None


def rankdata(values: list[float]) -> list[float]:
    order = np.argsort(values)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(values):
        end = index
        while end + 1 < len(values) and values[order[end + 1]] == values[order[index]]:
            end += 1
        rank = (index + end) / 2 + 1
        for cursor in range(index, end + 1):
            ranks[int(order[cursor])] = rank
        index = end + 1
    return ranks


def pearson(x: list[float], y: list[float]) -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    x_arr = x_arr - x_arr.mean()
    y_arr = y_arr - y_arr.mean()
    denom = np.linalg.norm(x_arr) * np.linalg.norm(y_arr)
    return float((x_arr @ y_arr) / denom) if denom > 0 else 0.0


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(rankdata(x), rankdata(y))


def collect_summary() -> dict[str, Any]:
    summary: dict[str, Any] = {"models": {}, "global": {}}

    proxy_values: list[float] = []
    accuracy_values: list[float] = []

    for model_key, spec in MODEL_SPECS.items():
        proxy_payload = load_json(spec["proxy"])
        fp16_score = load_fp16_score(spec["fp16"])
        model_entry: dict[str, Any] = {
            "display": spec["display"],
            "fp16": fp16_score,
            "methods": {},
        }

        new_eval = load_eval_scores(spec["new_result"])
        new_meta = load_json(spec["new_meta"])
        model_entry["methods"]["mmgdc"] = {
            "proxy": proxy_payload["datasets"]["mmgdc"],
            "eval": new_eval,
            "mean_quant_score": mean_quant_score(new_eval),
            "source_counts": new_meta["selected_summary"]["source_counts"],
        }

        for method in METHOD_ORDER[1:]:
            baseline_eval = load_eval_scores(BASELINE_ROOT / f"{spec['baseline_prefix']}_{method}" / "eval_results.json")
            if baseline_eval is None:
                baseline_eval = EVAL_OVERRIDES.get(model_key, {}).get(method)
            proxy_info = proxy_payload["datasets"].get(method)
            if proxy_info is None:
                continue
            model_entry["methods"][method] = {
                "proxy": proxy_info,
                "eval": baseline_eval,
                "mean_quant_score": mean_quant_score(baseline_eval),
            }

        available_rows = []
        for method, payload in model_entry["methods"].items():
            if payload["mean_quant_score"] is not None:
                available_rows.append((method, payload["proxy"]["proxy_generalization_score"], payload["mean_quant_score"]))
                proxy_values.append(payload["proxy"]["proxy_generalization_score"])
                accuracy_values.append(payload["mean_quant_score"])

        available_rows.sort(key=lambda item: item[2], reverse=True)
        model_entry["accuracy_ranking"] = [item[0] for item in available_rows]
        model_entry["proxy_ranking"] = [
            item[0] for item in sorted(available_rows, key=lambda item: item[1], reverse=True)
        ]
        model_entry["per_model_correlations"] = {
            "pearson": pearson([item[1] for item in available_rows], [item[2] for item in available_rows]),
            "spearman": spearman([item[1] for item in available_rows], [item[2] for item in available_rows]),
        }

        best_baseline_method = None
        best_baseline_score = -float("inf")
        for method, payload in model_entry["methods"].items():
            if method == "mmgdc" or payload["mean_quant_score"] is None:
                continue
            if payload["mean_quant_score"] > best_baseline_score:
                best_baseline_method = method
                best_baseline_score = payload["mean_quant_score"]
        model_entry["best_baseline"] = {
            "method": best_baseline_method,
            "mean_quant_score": best_baseline_score if best_baseline_method else None,
        }
        if model_entry["methods"]["mmgdc"]["mean_quant_score"] is not None and best_baseline_method is not None:
            model_entry["mmgdc_vs_best_baseline"] = (
                model_entry["methods"]["mmgdc"]["mean_quant_score"] - best_baseline_score
            )

        summary["models"][model_key] = model_entry

    summary["global"] = {
        "pearson": pearson(proxy_values, accuracy_values),
        "spearman": spearman(proxy_values, accuracy_values),
    }
    return summary


def figure_accuracy(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), sharey=False)
    for ax, (model_key, model_entry) in zip(axes, summary["models"].items()):
        methods = [method for method in METHOD_ORDER if method in model_entry["methods"]]
        values = [model_entry["methods"][method]["mean_quant_score"] for method in methods]
        colors = [COLORS[method] for method in methods]
        ax.bar(np.arange(len(methods)), values, color=colors, alpha=0.9)
        if model_entry["fp16"] is not None:
            ax.axhline(model_entry["fp16"], color="#111827", linestyle="--", linewidth=1.2)
        ax.set_title(model_entry["display"])
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels([METHOD_LABELS[method] for method in methods], rotation=45, ha="right")
        ax.set_ylabel("Mean Accuracy")
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("MMGDC vs Baselines: Mean Quantized Accuracy", y=1.02)
    fig.savefig(FIG_ROOT / "fig1_mmgdc_vs_baselines.png")
    plt.close(fig)


def figure_proxy_scatter(summary: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 5.5))
    markers = {
        "qwen3_06b": "o",
        "qwen3_4b": "s",
        "qwen3_8b": "^",
        "qwen3_5_9b": "D",
    }
    for model_key, model_entry in summary["models"].items():
        for method, payload in model_entry["methods"].items():
            score = payload["mean_quant_score"]
            if score is None:
                continue
            proxy = payload["proxy"]["proxy_generalization_score"]
            size = 120 if method == "mmgdc" else 65
            edge = "#111827" if method == "mmgdc" else "white"
            ax.scatter(
                proxy,
                score,
                s=size,
                marker=markers[model_key],
                color=COLORS[method],
                edgecolor=edge,
                linewidth=1.0,
                alpha=0.9,
            )
            if method in {"mmgdc", "selfgen_gep"}:
                ax.text(proxy + 0.002, score + 0.0005, f"{model_entry['display']} {METHOD_LABELS[method]}", fontsize=7)
    ax.set_xlabel("Proxy Generalization Score")
    ax.set_ylabel("Mean Quantized Accuracy")
    ax.set_title("Proxy Score vs Quantized Accuracy")
    ax.grid(alpha=0.25)
    fig.savefig(FIG_ROOT / "fig2_proxy_vs_accuracy.png")
    plt.close(fig)


def figure_source_mix(summary: dict[str, Any]) -> None:
    models = list(summary["models"].keys())
    all_sources = sorted(
        {
            source
            for model_entry in summary["models"].values()
            for source in model_entry["methods"]["mmgdc"]["source_counts"].keys()
        }
    )
    x = np.arange(len(models))
    bottom = np.zeros(len(models), dtype=float)
    palette = plt.cm.terrain(np.linspace(0.12, 0.88, len(all_sources)))
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for source, color in zip(all_sources, palette):
        values = np.array(
            [summary["models"][model_key]["methods"]["mmgdc"]["source_counts"].get(source, 0) for model_key in models],
            dtype=float,
        )
        ax.bar(x, values, bottom=bottom, label=source, color=color, edgecolor="white", linewidth=0.5)
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([summary["models"][model_key]["display"] for model_key in models], rotation=20, ha="right")
    ax.set_ylabel("Selected Samples")
    ax.set_title("MMGDC Source Composition")
    ax.legend(ncol=4, fontsize=8)
    fig.savefig(FIG_ROOT / "fig3_source_mix.png")
    plt.close(fig)


def figure_improvement(summary: dict[str, Any]) -> None:
    models = list(summary["models"].keys())
    improvements = [summary["models"][model_key].get("mmgdc_vs_best_baseline", 0.0) for model_key in models]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    colors = ["#0f766e" if value >= 0 else "#b91c1c" for value in improvements]
    ax.bar(np.arange(len(models)), improvements, color=colors, alpha=0.9)
    ax.axhline(0.0, color="#111827", linewidth=1.0)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([summary["models"][model_key]["display"] for model_key in models], rotation=20, ha="right")
    ax.set_ylabel("MMGDC - Best Baseline")
    ax.set_title("Average Accuracy Gain over Best 20260406 Baseline")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(FIG_ROOT / "fig4_mmgdc_gain.png")
    plt.close(fig)


def main() -> None:
    summary = collect_summary()
    (SUMMARY_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    figure_accuracy(summary)
    figure_proxy_scatter(summary)
    figure_source_mix(summary)
    figure_improvement(summary)
    print(json.dumps(summary["global"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()