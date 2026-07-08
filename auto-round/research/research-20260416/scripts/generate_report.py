#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render figures and REPORT.md for the 20260416 channel-anchor study.")
    parser.add_argument("--results-dir", required=True, help="Result directory produced by analyze_channel_gradient_anchor.py")
    parser.add_argument("--figures-dir", required=True, help="Directory used to write figures")
    parser.add_argument("--report-path", required=True, help="Markdown report output path")
    parser.add_argument("--top-k-figure", type=int, default=32, help="Top-K anchor channels shown in the scatter plot")
    parser.add_argument("--example-count", type=int, default=3, help="Number of top/bottom examples shown in the report")
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def preview_text(text: str, max_chars: int = 160) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def cumulative_ratio(values: list[float], end: int) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(array[: min(end, array.size)].sum())


def is_official_gsm8k_run(config: dict, scoring_summary: dict) -> bool:
    dataset_path = str(config.get("target_dataset", "")).lower()
    return "gsm8k" in dataset_path and int(scoring_summary.get("num_samples", 0)) > 1000


def pick_extreme_layers(values: list[float], count: int = 3) -> tuple[list[int], list[int]]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return [], []
    top_indices = np.argsort(-array, kind="stable")[: min(count, array.size)]
    bottom_indices = np.argsort(array, kind="stable")[: min(count, array.size)]
    return top_indices.tolist(), bottom_indices.tolist()


def plot_layer_mass(anchor_summary: dict, out_path: Path) -> None:
    layer_ids = np.arange(len(anchor_summary["layer_mass_ratio"]))
    values = np.asarray(anchor_summary["layer_mass_ratio"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=180)
    ax.plot(layer_ids, values, color="#235789", marker="o", linewidth=1.8, markersize=3.5)
    ax.fill_between(layer_ids, values, color="#cce3f2", alpha=0.55)
    ax.set_title("WikiText2 Anchor Layer Mass")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Mass Ratio")
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_top_channel_scatter(anchor_ranking: np.ndarray, top_k: int, out_path: Path) -> None:
    actual_top_k = min(top_k, anchor_ranking.shape[1])
    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    cmap = plt.get_cmap("viridis", actual_top_k)
    for layer_index in range(anchor_ranking.shape[0]):
        channel_indices = anchor_ranking[layer_index, :actual_top_k]
        ranks = np.arange(actual_top_k)
        ax.scatter(
            np.full(actual_top_k, layer_index, dtype=np.int32),
            channel_indices,
            c=ranks,
            cmap=cmap,
            vmin=0,
            vmax=max(actual_top_k - 1, 1),
            s=18,
            alpha=0.9,
            edgecolors="none",
        )
    ax.set_title(f"Top-{actual_top_k} Anchor Channels by Layer")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Hidden Channel Index")
    ax.grid(alpha=0.2, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_network_score_hist(scores: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4), dpi=180)
    bin_count = min(60, max(12, int(np.sqrt(max(scores.shape[0], 1)))))
    ax.hist(scores, bins=bin_count, color="#c1292e", alpha=0.78, edgecolor="#111111")
    ax.set_title("GSM8K Weighted Spearman Distribution")
    ax.set_xlabel("Weighted Spearman")
    ax.set_ylabel("Sample Count")
    ax.grid(alpha=0.22, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_layerwise_spearman(layer_mean: np.ndarray, layer_std: np.ndarray, out_path: Path) -> None:
    layer_ids = np.arange(layer_mean.shape[0])
    fig, ax = plt.subplots(figsize=(10, 4), dpi=180)
    ax.plot(layer_ids, layer_mean, color="#008148", linewidth=1.8)
    ax.fill_between(layer_ids, layer_mean - layer_std, layer_mean + layer_std, color="#93d5b3", alpha=0.45)
    ax.set_title("Layerwise Spearman vs WikiText2 Anchor")
    ax.set_xlabel("Layer Index")
    ax.set_ylabel("Spearman")
    ax.grid(alpha=0.22, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def build_example_lines(title: str, records: list[dict], count: int) -> list[str]:
    lines = [f"### {title}"]
    for record in records[:count]:
        top_layers, bottom_layers = pick_extreme_layers(record["layer_spearman"])
        lines.append(
            f"- rank={record['rank']}，sample_index={record['sample_index']}，weighted_spearman={record['network_spearman_weighted']:.4f}"
        )
        lines.append(f"  题目片段：{preview_text(record['text'])}")
        lines.append(
            f"  说明：top_layers={top_layers}，bottom_layers={bottom_layers}，mean_spearman={record['network_spearman_mean']:.4f}，loss={record['loss']:.4f}"
        )
    lines.append("")
    return lines


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir).expanduser().resolve()
    figures_dir = Path(args.figures_dir).expanduser().resolve()
    report_path = Path(args.report_path).expanduser().resolve()
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    config = load_json(results_dir / "analysis_config.json")
    reference_name = config["reference_name"]
    target_name = config["target_name"]
    anchor_summary = load_json(results_dir / f"{reference_name}_anchor_summary.json")
    scoring_summary = load_json(results_dir / f"{target_name}_scoring_summary.json")
    ranked_samples = load_json(results_dir / f"{target_name}_ranked_samples.json")
    anchor_payload = np.load(results_dir / f"{reference_name}_anchor_payload.npz")
    anchor_ranking = anchor_payload["anchor_ranking"]

    layer_mass_path = figures_dir / "wikitext2_anchor_layer_mass.png"
    top_channel_path = figures_dir / "wikitext2_top_channel_indices.png"
    histogram_path = figures_dir / "gsm8k_weighted_spearman_hist.png"
    layerwise_path = figures_dir / "gsm8k_layerwise_spearman.png"

    plot_layer_mass(anchor_summary, layer_mass_path)
    plot_top_channel_scatter(anchor_ranking, args.top_k_figure, top_channel_path)
    plot_network_score_hist(
        np.asarray([record["network_spearman_weighted"] for record in ranked_samples], dtype=np.float64),
        histogram_path,
    )
    plot_layerwise_spearman(
        np.asarray(scoring_summary["layer_spearman_mean"], dtype=np.float64),
        np.asarray(scoring_summary["layer_spearman_std"], dtype=np.float64),
        layerwise_path,
    )

    top_records = ranked_samples[: args.example_count]
    middle_start = max(0, len(ranked_samples) // 2 - args.example_count // 2)
    middle_records = ranked_samples[middle_start : middle_start + args.example_count]
    bottom_records = list(reversed(ranked_samples[-args.example_count :]))
    layer_mass_ratio = np.asarray(anchor_summary["layer_mass_ratio"], dtype=np.float64)
    layer_spearman_mean = np.asarray(scoring_summary["layer_spearman_mean"], dtype=np.float64)
    official_gsm8k = is_official_gsm8k_run(config, scoring_summary)
    target_scope_line = "- 这次目标侧使用的是官方 GSM8K train 全量样本，不再是 128 条校准子集。" if official_gsm8k else "- 这次目标侧使用的是指定的 GSM8K 样本文件。"

    report_lines: list[str] = [
        "# Qwen3-8B 在 WikiText2 锚点上的通道梯度分析报告",
        "",
        "## 1. 这次实验在做什么",
        f"- 先用 WikiText2 的 {anchor_summary['num_samples']} 条参考样本，统计 Qwen3-8B 每一层、每一个隐藏通道的平均梯度响应。",
        "- 然后把每一层的 4096 个通道按响应强弱从高到低排序，这个排序就当作这一层的锚点。",
        f"- 再拿 GSM8K 的 {scoring_summary['num_samples']} 条样本逐条去和这个锚点对比，看看它们在每一层的通道强弱排序有多像。",
        "- 最后把每层的相似度加权汇总，得到每条 GSM8K 样本的整网分数，用来做筛样参考。",
        "",
        "简单理解就是：先用 WikiText2 定一个“标准梯度画像”，再看 GSM8K 里的题目有多接近这个画像。",
        "",
        "## 2. 实验设置",
        f"- 模型：{config['model']}",
        f"- 参考数据集：{config['reference_dataset']}",
        f"- 目标数据集：{config['target_dataset']}",
        target_scope_line,
        f"- 通道强度统计方式：{config['channel_metric']}",
        f"- 最大长度：{config['max_length']}",
        f"- 参考样本数：{anchor_summary['num_samples']}",
        f"- 目标样本数：{scoring_summary['num_samples']}",
        "",
        "## 3. 指标怎么理解",
        "- 层内通道响应：把某一层输出梯度在 batch 和 token 维度上做平均，保留通道维度不变。这里默认用平方均值，所以每层最后得到一个长度为 4096 的通道强度向量。",
        "- 锚点：把 WikiText2 全部参考样本的层内通道向量做平均，得到这层“通常最活跃的是哪些通道”。",
        "- 单层相关性：用 Spearman 相关系数，比较 GSM8K 某条样本在这一层的通道强弱排序，和 WikiText2 锚点排序有多一致。",
        "- 整网分数：不是简单平均，而是按锚点在各层的能量占比加权。也就是说，锚点里更重要的层，对最后分数影响更大。",
        "",
        "## 4. WikiText2 锚点结果",
        f"- 模型一共 {anchor_summary['num_layers']} 层，每层 {anchor_summary['hidden_size']} 个通道。",
        f"- 参考样本平均长度为 {anchor_summary['sample_token_stats']['mean']:.2f} token，最短 {anchor_summary['sample_token_stats']['min']:.0f}，最长 {anchor_summary['sample_token_stats']['max']:.0f}。",
        f"- 参考集平均 loss 为 {anchor_summary['sample_loss_stats']['mean']:.4f}，标准差为 {anchor_summary['sample_loss_stats']['std']:.4f}。",
        f"- 锚点能量非常集中在前层。第 0 层单独占 {layer_mass_ratio[0] * 100:.2f}%，前 5 层合计占 {cumulative_ratio(anchor_summary['layer_mass_ratio'], 5) * 100:.2f}%，前 10 层合计约占 {cumulative_ratio(anchor_summary['layer_mass_ratio'], 10) * 100:.2f}%。",
        f"- 最强层是第 {int(np.argmax(layer_mass_ratio))} 层，最弱层是第 {int(np.argmin(layer_mass_ratio))} 层。",
        "",
        "这说明对这次 WikiText2 参考集来说，Qwen3-8B 的梯度通道模式主要由前面的层决定，越往后层，平均响应越弱。",
        "",
        f"![WikiText2 锚点层质量占比](figures/{layer_mass_path.name})",
        "",
        "上图展示的是每一层在整网锚点中的“重要程度”。曲线下降得很快，说明前层主导得很明显。",
        "",
        f"![WikiText2 每层 Top 通道索引](figures/{top_channel_path.name})",
        "",
        "上图展示的是每层最活跃的一批通道索引。完整的每层通道 index 排序已经保存在 results 目录下的 JSON 文件里，后续如果要做筛样、重排或者更换指标，都可以直接复用。",
        "",
        "## 5. GSM8K 整体相关性结果",
        f"- 加权 Spearman：均值 {scoring_summary['network_spearman_weighted_stats']['mean']:.4f}，中位数 {scoring_summary['network_spearman_weighted_stats']['median']:.4f}，最高 {scoring_summary['network_spearman_weighted_stats']['max']:.4f}，最低 {scoring_summary['network_spearman_weighted_stats']['min']:.4f}。",
        f"- 各层 Spearman 直接平均：均值 {scoring_summary['network_spearman_mean_stats']['mean']:.4f}，标准差 {scoring_summary['network_spearman_mean_stats']['std']:.4f}。",
        f"- 加权 log-Pearson：均值 {scoring_summary['network_pearson_log_weighted_stats']['mean']:.4f}。",
        f"- 加权 log-cosine：均值 {scoring_summary['network_cosine_log_weighted_stats']['mean']:.4f}。",
        "",
        "这些数值可以这样看：",
        f"- 如果一条样本的加权 Spearman 接近 {scoring_summary['network_spearman_weighted_stats']['max'] - 0.03:.2f} 到 {scoring_summary['network_spearman_weighted_stats']['max']:.2f}，说明它和 WikiText2 锚点比较接近，适合优先考虑。",
        f"- 如果只有 {scoring_summary['network_spearman_weighted_stats']['min']:.2f} 到 {scoring_summary['network_spearman_weighted_stats']['min'] + 0.05:.2f} 左右，说明它和锚点差得比较远，通常不应排在前面。",
        "- 因为前层权重大，所以有些样本虽然某些中后层相关性不差，但只要前几层偏得厉害，最后整网得分还是会被拉低。",
        "",
        f"![GSM8K 加权 Spearman 分布](figures/{histogram_path.name})",
        "",
        f"从分布图看，这次样本主要集中在 {np.quantile(np.asarray([record['network_spearman_weighted'] for record in ranked_samples], dtype=np.float64), 0.25):.2f} 到 {np.quantile(np.asarray([record['network_spearman_weighted'] for record in ranked_samples], dtype=np.float64), 0.75):.2f} 之间。",
        "",
        f"![GSM8K 各层 Spearman 走势](figures/{layerwise_path.name})",
        "",
        "层级走势也比较清楚：",
        f"- 最稳定、最相似的一层是第 {int(np.argmax(layer_spearman_mean))} 层，平均 Spearman 约为 {float(np.max(layer_spearman_mean)):.4f}。",
        f"- 最弱的一层是第 {int(np.argmin(layer_spearman_mean))} 层，平均 Spearman 约为 {float(np.min(layer_spearman_mean)):.4f}。",
        "- 可以把它理解成：不同样本虽然都在做数学题，但并不是每一层都同样像 WikiText2 锚点，有些层更稳定，有些层更挑样本。",
        "",
        "## 6. GSM8K 样例说明",
        "",
        "下面给出高分、中间、低分样本各 3 个例子。这里的：",
        "- top_layers 表示这条样本里和锚点最一致的层。",
        "- bottom_layers 表示这条样本里相对最不一致的层。",
        "- mean_spearman 是所有层直接平均后的相关性。",
        "- weighted_spearman 是最终用于排序的整网分数。",
        "",
    ]

    report_lines.extend(build_example_lines("高分样本", top_records, args.example_count))
    report_lines.append("这批样本通常在关键层上更接近锚点，所以更适合排在前面。")
    report_lines.append("")
    report_lines.extend(build_example_lines("中间样本", middle_records, args.example_count))
    report_lines.append("这些样本不是差，而是“有像的地方，也有不像的地方”，通常是筛样时的边界区域。")
    report_lines.append("")
    report_lines.extend(build_example_lines("低分样本", bottom_records, args.example_count))
    report_lines.append("低分样本最常见的问题，是前几层和锚点偏得更远，所以整网加权后分数会明显掉下来。")
    report_lines.append("")

    report_lines.extend(
        [
            "## 7. 一句话结论",
            "- 如果把 WikiText2 当作参考锚点，那么筛样重点主要还是看前层和若干稳定中层。",
            "- GSM8K 中分数更高的样本，通常在关键层上与锚点更一致，而且不会在前几层偏得太厉害。",
            "- 真正做筛选时，可以优先保留 weighted_spearman 更高的样本，通常先看排在前 20% 到 30% 的部分会更稳妥。",
            "",
            "## 8. 输出文件清单",
            f"- 锚点汇总：results/{reference_name}_anchor_summary.json",
            f"- 完整锚点排序：results/{reference_name}_anchor_rankings.json",
            f"- 目标样本逐条打分：results/{target_name}_sample_scores.jsonl",
            f"- 目标样本排序结果：results/{target_name}_ranked_samples.json",
            f"- 数值矩阵文件：results/{reference_name}_anchor_payload.npz 和 results/{target_name}_response_payload.npz（后者默认保存层相关性矩阵，只有显式打开开关时才额外保存原始 response tensor）",
            "",
        ]
    )

    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()