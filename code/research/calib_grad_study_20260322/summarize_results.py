#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize gradient and cross-domain evaluation results.")
    parser.add_argument("--gradient-root", required=True, help="Output root of compute_first_block_gradients.py")
    parser.add_argument("--cross-domain-eval", required=True, help="cross_domain_eval.json path")
    parser.add_argument(
        "--blockwise-grad",
        action="append",
        required=True,
        help="Blockwise gradmean spec in the form name=path.",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for summary plots and json.")
    return parser.parse_args()


def parse_name_map(specs: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for spec in specs:
        name, value = spec.split("=", 1)
        result[name.strip()] = value.strip()
    return result


def flatten_tensor_dict(tensor_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    pieces = [tensor_dict[key].reshape(-1).float().cpu() for key in sorted(tensor_dict.keys())]
    return torch.cat(pieces, dim=0)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm().item() * b.norm().item())
    if denom <= 0:
        return 0.0
    value = float(torch.dot(a, b).item() / denom)
    return max(min(value, 1.0), -1.0)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size <= 1:
        return 0.0
    x_center = x - x.mean()
    y_center = y - y.mean()
    denom = np.linalg.norm(x_center) * np.linalg.norm(y_center)
    if denom <= 0:
        return 0.0
    return float(np.dot(x_center, y_center) / denom)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_corr(rankdata(x), rankdata(y))


def plot_heatmap(matrix: np.ndarray, labels: list[str], title: str, out_path: Path, cmap: str = "viridis") -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=160)
    image = ax.imshow(matrix, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    gradient_root = Path(args.gradient_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overview = json.loads((gradient_root / "gradient_overview.json").read_text(encoding="utf-8"))
    datasets = list(overview["datasets"].keys())

    whole_grad_flat: dict[str, torch.Tensor] = {}
    whole_scores: dict[str, dict[str, float]] = {}
    input_profiles_mean: dict[str, torch.Tensor] = {}
    for dataset_name in datasets:
        dataset_dir = gradient_root / dataset_name
        grad_pth = dataset_dir / f"{dataset_name}_whole_firstblock_gradmean.pth"
        grad_dict = torch.load(grad_pth, map_location="cpu")
        whole_grad_flat[dataset_name] = flatten_tensor_dict(grad_dict)
        profile_npz = np.load(dataset_dir / f"{dataset_name}_input_grad_profiles.npz")
        input_profiles_mean[dataset_name] = torch.tensor(profile_npz["normalized_profiles"].mean(axis=0))
        dataset_summary = overview["datasets"][dataset_name]
        whole_scores[dataset_name] = {
            "robust_grad_coverage": float(dataset_summary["robust_grad_coverage"]),
            "mean_input_grad_l2_sq": float(dataset_summary["mean_input_grad_l2_sq"]),
            "gradient_effective_rank_ratio": float(dataset_summary["gradient_effective_rank_ratio"]),
            "mean_input_grad_profile_entropy": float(dataset_summary["mean_input_grad_profile_entropy"]),
            "layer_energy_entropy": float(dataset_summary["layer_energy_entropy"]),
        }

    blockwise_specs = parse_name_map(args.blockwise_grad)
    blockwise_flat: dict[str, torch.Tensor] = {}
    for dataset_name, path in blockwise_specs.items():
        blockwise_flat[dataset_name] = flatten_tensor_dict(torch.load(path, map_location="cpu"))

    whole_matrix = np.zeros((len(datasets), len(datasets)), dtype=np.float64)
    blockwise_matrix = np.zeros_like(whole_matrix)
    input_profile_matrix = np.zeros_like(whole_matrix)
    for i, lhs in enumerate(datasets):
        for j, rhs in enumerate(datasets):
            whole_matrix[i, j] = cosine_similarity(whole_grad_flat[lhs], whole_grad_flat[rhs])
            blockwise_matrix[i, j] = cosine_similarity(blockwise_flat[lhs], blockwise_flat[rhs])
            input_profile_matrix[i, j] = cosine_similarity(input_profiles_mean[lhs], input_profiles_mean[rhs])

    plot_heatmap(whole_matrix, datasets, "Whole-model first-block grad cosine", out_dir / "whole_grad_cosine.png")
    plot_heatmap(blockwise_matrix, datasets, "Blockwise-reconstruction grad cosine", out_dir / "blockwise_grad_cosine.png")
    plot_heatmap(
        input_profile_matrix,
        datasets,
        "First-block input-gradient profile cosine",
        out_dir / "input_profile_cosine.png",
    )

    whole_vs_blockwise = {
        dataset_name: cosine_similarity(whole_grad_flat[dataset_name], blockwise_flat[dataset_name])
        for dataset_name in datasets
    }

    normalized_whole = {
        dataset_name: whole_grad_flat[dataset_name] / whole_grad_flat[dataset_name].norm().clamp_min(1e-12)
        for dataset_name in datasets
    }
    pool_centroid = torch.stack([normalized_whole[name] for name in datasets], dim=0).mean(dim=0)
    pool_centroid = pool_centroid / pool_centroid.norm().clamp_min(1e-12)

    strengths = np.array([whole_scores[name]["mean_input_grad_l2_sq"] for name in datasets], dtype=np.float64)
    pooled_log_strength = float(np.log(strengths).mean())
    pooled_geomean_strength = float(np.exp(pooled_log_strength))
    center_match_metrics = {}
    for dataset_name in datasets:
        centroid_cosine = cosine_similarity(normalized_whole[dataset_name], pool_centroid)
        strength = whole_scores[dataset_name]["mean_input_grad_l2_sq"]
        strength_match = float(np.exp(-abs(np.log(strength) - pooled_log_strength)))
        centrality = float(np.mean([whole_matrix[datasets.index(dataset_name), j] for j in range(len(datasets)) if datasets[j] != dataset_name]))
        center_match_metrics[dataset_name] = {
            "centroid_cosine": centroid_cosine,
            "mean_pairwise_cosine": centrality,
            "strength_match_to_pool": strength_match,
            "pool_matched_grad_robustness": centroid_cosine * strength_match,
        }

    cross_eval = json.loads(Path(args.cross_domain_eval).read_text(encoding="utf-8"))
    mean_ce_gap = np.array([cross_eval["results"][name]["mean_ce_gap_vs_fp"] for name in datasets], dtype=np.float64)
    robust_grad_coverage = np.array([whole_scores[name]["robust_grad_coverage"] for name in datasets], dtype=np.float64)
    effective_rank_ratio = np.array(
        [whole_scores[name]["gradient_effective_rank_ratio"] for name in datasets],
        dtype=np.float64,
    )
    strength = np.array([whole_scores[name]["mean_input_grad_l2_sq"] for name in datasets], dtype=np.float64)
    centroid_cosines = np.array([center_match_metrics[name]["centroid_cosine"] for name in datasets], dtype=np.float64)
    mean_pairwise_cosines = np.array(
        [center_match_metrics[name]["mean_pairwise_cosine"] for name in datasets],
        dtype=np.float64,
    )
    strength_match_to_pool = np.array(
        [center_match_metrics[name]["strength_match_to_pool"] for name in datasets],
        dtype=np.float64,
    )
    pool_matched_grad_robustness = np.array(
        [center_match_metrics[name]["pool_matched_grad_robustness"] for name in datasets],
        dtype=np.float64,
    )

    quantized_model_names = [name for name in cross_eval["results"].keys() if name != "fp"]
    quantized_model_mean_ce_gap = {
        name: float(cross_eval["results"][name]["mean_ce_gap_vs_fp"]) for name in quantized_model_names
    }
    quantized_model_mean_ppl_ratio = {
        name: float(cross_eval["results"][name]["mean_ppl_ratio_vs_fp"]) for name in quantized_model_names
    }
    sorted_models = sorted(quantized_model_mean_ce_gap.items(), key=lambda item: item[1])
    best_model_name, best_model_ce_gap = sorted_models[0]
    best_single_domain_name, best_single_domain_ce_gap = min(
        ((name, quantized_model_mean_ce_gap[name]) for name in datasets),
        key=lambda item: item[1],
    )

    metrics_summary = {
        "datasets": datasets,
        "whole_grad_cosine_matrix": whole_matrix.tolist(),
        "blockwise_grad_cosine_matrix": blockwise_matrix.tolist(),
        "input_profile_cosine_matrix": input_profile_matrix.tolist(),
        "whole_vs_blockwise_same_dataset_cosine": whole_vs_blockwise,
        "correlations": {
            "robust_grad_coverage_vs_mean_ce_gap": {
                "pearson": pearson_corr(robust_grad_coverage, mean_ce_gap),
                "spearman": spearman_corr(robust_grad_coverage, mean_ce_gap),
            },
            "effective_rank_ratio_vs_mean_ce_gap": {
                "pearson": pearson_corr(effective_rank_ratio, mean_ce_gap),
                "spearman": spearman_corr(effective_rank_ratio, mean_ce_gap),
            },
            "strength_vs_mean_ce_gap": {
                "pearson": pearson_corr(strength, mean_ce_gap),
                "spearman": spearman_corr(strength, mean_ce_gap),
            },
            "centroid_cosine_vs_mean_ce_gap": {
                "pearson": pearson_corr(centroid_cosines, mean_ce_gap),
                "spearman": spearman_corr(centroid_cosines, mean_ce_gap),
            },
            "mean_pairwise_cosine_vs_mean_ce_gap": {
                "pearson": pearson_corr(mean_pairwise_cosines, mean_ce_gap),
                "spearman": spearman_corr(mean_pairwise_cosines, mean_ce_gap),
            },
            "strength_match_to_pool_vs_mean_ce_gap": {
                "pearson": pearson_corr(strength_match_to_pool, mean_ce_gap),
                "spearman": spearman_corr(strength_match_to_pool, mean_ce_gap),
            },
            "pool_matched_grad_robustness_vs_mean_ce_gap": {
                "pearson": pearson_corr(pool_matched_grad_robustness, mean_ce_gap),
                "spearman": spearman_corr(pool_matched_grad_robustness, mean_ce_gap),
            },
        },
        "gradient_scores": whole_scores,
        "pool_center": {
            "pooled_geomean_strength": pooled_geomean_strength,
            "per_dataset": center_match_metrics,
        },
        "cross_domain_mean_ce_gap": {
            dataset_name: float(mean_ce_gap[idx]) for idx, dataset_name in enumerate(datasets)
        },
        "quantized_model_ranking": [
            {
                "name": name,
                "mean_ce_gap_vs_fp": float(ce_gap),
                "mean_ppl_ratio_vs_fp": quantized_model_mean_ppl_ratio[name],
            }
            for name, ce_gap in sorted_models
        ],
        "closed_loop_validation": {
            "best_model": {
                "name": best_model_name,
                "mean_ce_gap_vs_fp": float(best_model_ce_gap),
            },
            "best_single_domain_model": {
                "name": best_single_domain_name,
                "mean_ce_gap_vs_fp": float(best_single_domain_ce_gap),
            },
            "poolmatch": {
                "mean_ce_gap_vs_fp": quantized_model_mean_ce_gap.get("poolmatch"),
                "mean_ppl_ratio_vs_fp": quantized_model_mean_ppl_ratio.get("poolmatch"),
                "improvement_vs_best_single_domain": (
                    float(best_single_domain_ce_gap - quantized_model_mean_ce_gap["poolmatch"])
                    if "poolmatch" in quantized_model_mean_ce_gap
                    else None
                ),
                "relative_improvement_vs_best_single_domain": (
                    float(
                        (best_single_domain_ce_gap - quantized_model_mean_ce_gap["poolmatch"])
                        / max(best_single_domain_ce_gap, 1e-12)
                    )
                    if "poolmatch" in quantized_model_mean_ce_gap
                    else None
                ),
            },
        },
    }

    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    for dataset_name in datasets:
        ax.scatter(
            whole_scores[dataset_name]["robust_grad_coverage"],
            cross_eval["results"][dataset_name]["mean_ce_gap_vs_fp"],
            s=70,
            label=dataset_name,
        )
        ax.annotate(dataset_name, (
            whole_scores[dataset_name]["robust_grad_coverage"],
            cross_eval["results"][dataset_name]["mean_ce_gap_vs_fp"],
        ))
    ax.set_xlabel("Robust Grad Coverage")
    ax.set_ylabel("Mean CE gap vs FP")
    ax.set_title("Candidate metric vs cross-domain quantization degradation")
    fig.tight_layout()
    fig.savefig(out_dir / "metric_vs_ce_gap.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    model_labels = [name for name, _ in sorted_models]
    model_values = [ce_gap for _, ce_gap in sorted_models]
    colors = ["#d95f02" if name == "poolmatch" else "#4c78a8" for name in model_labels]
    ax.bar(model_labels, model_values, color=colors)
    ax.set_ylabel("Mean CE gap vs FP")
    ax.set_title("Cross-domain degradation of quantized models")
    ax.tick_params(axis="x", rotation=30)
    for idx, value in enumerate(model_values):
        ax.text(idx, value, f"{value:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "quant_model_mean_ce_gap.png")
    plt.close(fig)

    with (out_dir / "summary_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_summary, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()