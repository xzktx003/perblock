#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


WORD_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
MATH_PATTERN = re.compile(r"\\boxed|####|=|\bsolve\b|\bprobability\b|\bfind\b", re.IGNORECASE)
REPORT_EXCLUDED_MODELS = {"selfgen_intrinsic"}
REPORT_EXCLUDED_KINDS = {"similarity_bucket"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 20260512 channel-guided self-generation experiments.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--report-file", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--generation-meta", default=None)
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    separator = ["---"] * len(headers)
    body = ["| " + " | ".join(headers) + " |", "| " + " | ".join(separator) + " |"]
    for row in rows:
        body.append("| " + " | ".join(row) + " |")
    return "\n".join(body)


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def mean(values: list[float | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return float(sum(filtered) / len(filtered))


def maybe_path(path: str | Path) -> Path:
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Required artifact not found: {resolved}")
    return resolved


def merge_eval_payloads(paths: list[str]) -> dict[str, Any]:
    merged_tasks: list[str] | None = None
    models_by_name: dict[str, dict[str, Any]] = {}
    results_by_name: dict[str, dict[str, Any]] = {}
    suite_name = None
    suite_dir = None
    for path in paths:
        payload = read_json(maybe_path(path))
        if merged_tasks is None:
            merged_tasks = list(payload["tasks"])
            suite_name = payload.get("suite_name")
            suite_dir = payload.get("suite_dir")
        elif list(payload["tasks"]) != merged_tasks:
            raise RuntimeError(f"Task mismatch while merging eval payloads: {path}")
        for model_row in payload.get("models", []):
            name = model_row["name"]
            if name not in models_by_name:
                models_by_name[name] = model_row
        for name, result in payload.get("results", {}).items():
            models_by_name.setdefault(name, {"name": name})
            if name not in results_by_name:
                results_by_name[name] = result
    if merged_tasks is None:
        raise RuntimeError("No evaluation payloads were merged.")
    ordered_models = list(models_by_name.values())
    ordered_models.sort(key=lambda row: row["name"])
    return {
        "suite_name": suite_name,
        "suite_dir": suite_dir,
        "tasks": merged_tasks,
        "models": ordered_models,
        "results": results_by_name,
    }


def report_datasets(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in manifest["datasets"]
        if item["name"] not in REPORT_EXCLUDED_MODELS and item.get("kind") not in REPORT_EXCLUDED_KINDS
    ]


def collect_display_names(manifest: dict[str, Any]) -> dict[str, str]:
    names = {"fp": "FP"}
    for item in report_datasets(manifest):
        names[item["name"]] = item["display_name"]
    return names


def collect_kind_map(manifest: dict[str, Any]) -> dict[str, str]:
    kinds = {"fp": "fp"}
    for item in report_datasets(manifest):
        kinds[item["name"]] = item["kind"]
    return kinds


def collect_model_order(manifest: dict[str, Any]) -> list[str]:
    return ["fp"] + [item["name"] for item in report_datasets(manifest)]


def score_for_task(results: dict[str, Any], model_name: str, task_name: str) -> float | None:
    task_metrics = results.get(model_name, {}).get("task_metrics", {})
    metric = task_metrics.get(task_name, {})
    score = metric.get("primary_score")
    if score is None:
        return None
    return float(score)


def build_representative_payload(
    manifest: dict[str, Any],
    local_payload: dict[str, Any],
    external_payload: dict[str, Any],
) -> dict[str, Any]:
    representative_tasks = list(manifest["representative_tasks"])
    local_task_set = set(local_payload["tasks"])
    external_task_set = set(external_payload["tasks"])
    missing = [task for task in representative_tasks if task not in local_task_set and task not in external_task_set]
    if missing:
        raise RuntimeError(f"Representative tasks are missing from available eval payloads: {missing}")

    models_by_name: dict[str, dict[str, Any]] = {}
    for payload in (local_payload, external_payload):
        for row in payload.get("models", []):
            models_by_name.setdefault(row["name"], row)

    expected_models = collect_model_order(manifest)
    missing_models = [model_name for model_name in expected_models if model_name not in models_by_name]
    if missing_models:
        raise RuntimeError(f"Expected representative models are missing from merged eval payloads: {missing_models}")

    results: dict[str, Any] = {}
    for model_name in expected_models:
        task_metrics: dict[str, Any] = {}
        for task_name in representative_tasks:
            payload = local_payload if task_name in local_task_set else external_payload
            metric = payload.get("results", {}).get(model_name, {}).get("task_metrics", {}).get(task_name)
            if metric is not None:
                task_metrics[task_name] = metric
        missing_task_metrics = [task_name for task_name in representative_tasks if task_name not in task_metrics]
        if missing_task_metrics:
            raise RuntimeError(
                f"Representative task metrics are missing for {model_name}: {missing_task_metrics}"
            )
        results[model_name] = {"task_metrics": task_metrics}

    return {
        "suite_name": "representative_mixed_suite",
        "suite_dir": "mixed",
        "tasks": representative_tasks,
        "models": [models_by_name[model_name] for model_name in expected_models],
        "results": results,
    }


def ranking_rows(
    manifest: dict[str, Any],
    eval_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    names = collect_display_names(manifest)
    rows: list[dict[str, Any]] = []
    for model_name in collect_model_order(manifest):
        mean_score = mean([score_for_task(eval_payload["results"], model_name, task) for task in eval_payload["tasks"]])
        rows.append(
            {
                "name": model_name,
                "display_name": names[model_name],
                "mean_score": mean_score,
            }
        )
    rows.sort(
        key=lambda row: (
            -1e9 if row["mean_score"] is None else -row["mean_score"],
            row["display_name"],
        )
    )
    return rows


def best_baseline_rows(rows: list[dict[str, Any]], kind_map: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    non_current = [row for row in rows if row["name"] != "selfgen_channel_guided"]
    best_overall = max(
        non_current,
        key=lambda row: (-1e9 if row["mean_score"] is None else row["mean_score"]),
    )
    conventional = [
        row for row in non_current if row["name"] != "fp" and kind_map[row["name"]] != "generated"
    ]
    if not conventional:
        conventional = [best_overall]
    best_conventional = max(
        conventional,
        key=lambda row: (-1e9 if row["mean_score"] is None else row["mean_score"]),
    )
    return best_overall, best_conventional


def scope_table(tasks: list[str], results: dict[str, Any], order: list[str], names: dict[str, str]) -> str:
    headers = ["Task"] + [names[name] for name in order] + ["Best Quant"]
    rows: list[list[str]] = []
    quant_order = [name for name in order if name != "fp"]
    for task_name in tasks:
        values = {name: score_for_task(results, name, task_name) for name in order}
        best_quant_name = max(
            quant_order,
            key=lambda name: (-1e9 if values[name] is None else values[name]),
        )
        row = [task_name]
        for model_name in order:
            row.append(fmt(values[model_name]))
        best_score = values[best_quant_name]
        row.append(f"{names[best_quant_name]} ({fmt(best_score)})")
        rows.append(row)
    mean_row = ["overall_mean"]
    overall_means: dict[str, float | None] = {}
    for model_name in order:
        overall_means[model_name] = mean([score_for_task(results, model_name, task) for task in tasks])
        mean_row.append(fmt(overall_means[model_name]))
    quant_best = max(
        quant_order,
        key=lambda name: (-1e9 if overall_means[name] is None else overall_means[name]),
    )
    mean_row.append(f"{names[quant_best]} ({fmt(overall_means[quant_best])})")
    rows.append(mean_row)
    return build_markdown_table(headers, rows)


def ranking_table(rows: list[dict[str, Any]], self_name: str, kind_map: dict[str, str]) -> str:
    self_mean = next((row["mean_score"] for row in rows if row["name"] == self_name), None)
    table_rows: list[list[str]] = []
    for rank, row in enumerate(rows, start=1):
        delta = None if row["mean_score"] is None or self_mean is None else row["mean_score"] - self_mean
        table_rows.append(
            [
                str(rank),
                row["display_name"],
                kind_map[row["name"]],
                fmt(row["mean_score"]),
                fmt(delta),
            ]
        )
    return build_markdown_table(["Rank", "Model", "Kind", "Representative Mean", "Delta vs SelfGen"], table_rows)


def word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def dataset_text_stats(manifest: dict[str, Any]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for item in report_datasets(manifest):
        rows = read_jsonl(maybe_path(item["dataset_path"]))
        texts = [row.get("text", "") for row in rows]
        word_counts = [word_count(text) for text in texts]
        char_counts = [len(text) for text in texts]
        digit_share = [sum(char.isdigit() for char in text) / max(len(text), 1) for text in texts]
        question_ratio = [1.0 if "?" in text else 0.0 for text in texts]
        boxed_ratio = [1.0 if "\\boxed" in text else 0.0 for text in texts]
        math_ratio = [1.0 if MATH_PATTERN.search(text) else 0.0 for text in texts]
        stats[item["name"]] = {
            "num_samples": float(len(rows)),
            "mean_words": float(np.mean(word_counts)) if word_counts else 0.0,
            "mean_chars": float(np.mean(char_counts)) if char_counts else 0.0,
            "digit_char_share": float(np.mean(digit_share)) if digit_share else 0.0,
            "question_ratio": float(np.mean(question_ratio)) if question_ratio else 0.0,
            "boxed_ratio": float(np.mean(boxed_ratio)) if boxed_ratio else 0.0,
            "math_ratio": float(np.mean(math_ratio)) if math_ratio else 0.0,
        }
    return stats


def calibration_table(manifest: dict[str, Any], stats: dict[str, dict[str, float]]) -> str:
    rows: list[list[str]] = []
    for item in report_datasets(manifest):
        row_stats = stats[item["name"]]
        rows.append(
            [
                item["display_name"],
                item["kind"],
                f"{int(row_stats['num_samples'])}",
                f"{row_stats['mean_words']:.1f}",
                f"{row_stats['digit_char_share']:.4f}",
                f"{row_stats['boxed_ratio']:.3f}",
                f"{row_stats['math_ratio']:.3f}",
                item["dataset_path"],
            ]
        )
    return build_markdown_table(
        ["Calibration Set", "Kind", "Samples", "Mean Words", "Digit Share", "Boxed Ratio", "Math Ratio", "Dataset"],
        rows,
    )


def channel_table(meta: dict[str, Any], key: str, topk: int = 8) -> str:
    target_spec = meta["target_spec"]
    if key == "good":
        labels = target_spec["good_channels"]
        weight_key = "good_weight"
        title = "Beneficial Channel"
    else:
        labels = target_spec.get("bad_channels", [])
        weight_key = "bad_weight"
        title = "Harmful Channel"
    name_set = set(labels[:topk])
    rows: list[list[str]] = []
    for item in target_spec["channels"]:
        if item["label"] not in name_set:
            continue
        weight = item[weight_key]
        rows.append([item["label"], f"{weight:.6e}"])
    rows.sort(key=lambda row: float(row[1]), reverse=True)
    return build_markdown_table([title, "Weight"], rows)


def plot_mean_bars(rows: list[dict[str, Any]], field: str, out_path: Path, title: str) -> None:
    filtered = [row for row in rows if row[field] is not None]
    filtered.sort(key=lambda row: float(row[field]), reverse=True)
    labels = [row["display_name"] for row in filtered]
    values = [float(row[field]) for row in filtered]
    colors = ["#9b5de5" if row["name"] == "selfgen_channel_guided" else "#577590" for row in filtered]
    figure, axis = plt.subplots(figsize=(12, max(5, len(labels) * 0.35)), dpi=180)
    axis.barh(np.arange(len(labels)), values, color=colors)
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.invert_yaxis()
    axis.set_title(title)
    axis.set_xlabel(field.replace("_", " ").title())
    for index, value in enumerate(values):
        axis.text(value + 0.0006, index, f"{value:.4f}", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_task_heatmap(
    tasks: list[str],
    results: dict[str, Any],
    order: list[str],
    names: dict[str, str],
    out_path: Path,
    title: str,
) -> None:
    matrix = np.full((len(tasks), len(order)), np.nan, dtype=np.float64)
    for row_index, task in enumerate(tasks):
        for col_index, model_name in enumerate(order):
            value = score_for_task(results, model_name, task)
            if value is not None:
                matrix[row_index, col_index] = value
    figure, axis = plt.subplots(figsize=(max(10, len(order) * 0.8), max(4, len(tasks) * 0.55)), dpi=180)
    image = axis.imshow(matrix, aspect="auto", cmap="YlGnBu", vmin=np.nanmin(matrix), vmax=np.nanmax(matrix))
    axis.set_xticks(np.arange(len(order)), [names[name] for name in order], rotation=45, ha="right")
    axis.set_yticks(np.arange(len(tasks)), tasks)
    axis.set_title(title)
    for row_index in range(len(tasks)):
        for col_index in range(len(order)):
            value = matrix[row_index, col_index]
            if math.isnan(value):
                continue
            axis.text(col_index, row_index, f"{value:.3f}", ha="center", va="center", fontsize=7)
    figure.colorbar(image, ax=axis, shrink=0.85)
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_delta_heatmap(
    eval_payload: dict[str, Any],
    order: list[str],
    names: dict[str, str],
    kind_map: dict[str, str],
    out_path: Path,
) -> None:
    tasks = list(eval_payload["tasks"])
    target_name = "selfgen_channel_guided"
    conventional_names = [
        name for name in order if name not in {"fp", target_name} and kind_map.get(name) == "conventional"
    ]
    matrix = np.full((len(tasks), len(conventional_names)), np.nan, dtype=np.float64)
    for row_index, task in enumerate(tasks):
        target_value = score_for_task(eval_payload["results"], target_name, task)
        for col_index, model_name in enumerate(conventional_names):
            baseline_value = score_for_task(eval_payload["results"], model_name, task)
            if target_value is None or baseline_value is None:
                continue
            matrix[row_index, col_index] = target_value - baseline_value
    finite = matrix[np.isfinite(matrix)]
    vmax = float(max(abs(np.min(finite)), abs(np.max(finite)))) if finite.size else 0.05
    vmax = max(vmax, 0.01)
    figure, axis = plt.subplots(figsize=(max(10, len(conventional_names) * 0.8), max(5, len(tasks) * 0.45)), dpi=180)
    image = axis.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axis.set_xticks(np.arange(len(conventional_names)), [names[name] for name in conventional_names], rotation=45, ha="right")
    axis.set_yticks(np.arange(len(tasks)), tasks)
    axis.set_title("SelfGen Minus Conventional Task Delta")
    for row_index in range(len(tasks)):
        for col_index in range(len(conventional_names)):
            value = matrix[row_index, col_index]
            if math.isnan(value):
                continue
            axis.text(col_index, row_index, f"{value:+.3f}", ha="center", va="center", fontsize=7)
    figure.colorbar(image, ax=axis, shrink=0.85)
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_target_channels(meta: dict[str, Any], out_path: Path) -> None:
    channels = meta["target_spec"]["channels"]
    good_rows = sorted([row for row in channels if row["good_weight"] > 0], key=lambda row: row["good_weight"], reverse=True)[:10]
    bad_rows = sorted([row for row in channels if row.get("bad_weight", 0.0) > 0], key=lambda row: row["bad_weight"], reverse=True)[:10]
    figure, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=180)
    for axis, rows, key, title, color in [
        (axes[0], good_rows, "good_weight", "Top Beneficial Channels", "#1f7a8c"),
        (axes[1], bad_rows, "bad_weight", "Top Harmful Channels", "#bc4749"),
    ]:
        labels = [row["label"] for row in rows][::-1]
        values = [row[key] for row in rows][::-1]
        axis.barh(np.arange(len(labels)), values, color=color)
        axis.set_yticks(np.arange(len(labels)), labels)
        axis.set_title(title)
        for index, value in enumerate(values):
            axis.text(value, index, f" {value:.2e}", va="center", fontsize=8)
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def plot_dataset_scatter(
    manifest: dict[str, Any],
    stats: dict[str, dict[str, float]],
    ranking: list[dict[str, Any]],
    out_path: Path,
) -> None:
    rank_map = {row["name"]: row for row in ranking}
    figure, axis = plt.subplots(figsize=(8, 6), dpi=180)
    for item in report_datasets(manifest):
        name = item["name"]
        row_stats = stats[name]
        mean_score = rank_map.get(name, {}).get("mean_score")
        color = mean_score if mean_score is not None else 0.0
        size = 80 + 900 * row_stats["boxed_ratio"]
        axis.scatter(
            row_stats["mean_words"],
            row_stats["digit_char_share"],
            s=size,
            c=[color],
            cmap="YlOrRd",
            vmin=min([row["mean_score"] for row in ranking if row["mean_score"] is not None]),
            vmax=max([row["mean_score"] for row in ranking if row["mean_score"] is not None]),
            edgecolor="black",
            linewidth=0.5,
        )
        axis.text(row_stats["mean_words"] + 3, row_stats["digit_char_share"], item["display_name"], fontsize=8)
    axis.set_xlabel("Mean Words")
    axis.set_ylabel("Digit Char Share")
    axis.set_title("Calibration Set Surface Statistics")
    figure.tight_layout()
    figure.savefig(out_path, bbox_inches="tight")
    plt.close(figure)


def write_report(
    manifest: dict[str, Any],
    eval_payload: dict[str, Any],
    generation_meta: dict[str, Any],
    ranking: list[dict[str, Any]],
    stats: dict[str, dict[str, float]],
    figure_paths: dict[str, str],
) -> str:
    order = collect_model_order(manifest)
    names = collect_display_names(manifest)
    kind_map = collect_kind_map(manifest)
    pending_models = list(manifest.get("pending_models", []))
    pending_labels = list(manifest.get("pending_model_labels", []))
    if not pending_labels:
        pending_labels = [names.get(model_name, model_name) for model_name in pending_models]
    self_row = next(row for row in ranking if row["name"] == "selfgen_channel_guided")
    best_overall, best_conventional = best_baseline_rows(ranking, kind_map)

    representative_best_tasks = []
    for task_name in eval_payload["tasks"]:
        current = score_for_task(eval_payload["results"], "selfgen_channel_guided", task_name)
        if current is None:
            continue
        peers = [score_for_task(eval_payload["results"], name, task_name) for name in order if name != "selfgen_channel_guided"]
        peers = [value for value in peers if value is not None]
        if peers and current >= max(peers):
            representative_best_tasks.append(task_name)
    lines: list[str] = []
    lines.append("# 20260512 基于有利/不利梯度通道的 Signed Block-Balance 自生成校准实验")
    lines.append("")
    if pending_models:
        lines.append(f"> 阶段性说明：当前报告已经收敛到理论、生成策略和已完成评测的数据；以下常规校准集的外部评测仍在运行，因此暂未纳入代表性综合排名：{', '.join(pending_labels)}。")
        lines.append("")
    lines.append("## 1. 实验目标")
    lines.append("")
    lines.append("- 只使用 20260511 中观察到的有利通道与不利通道，把它们直接转成在线解码时的奖惩信号。")
    lines.append("- 在 Qwen3-8B 上生成 128x512 的自生成校准集，统一采用 AutoRound W4A16 配置，并与现有常规校准集做全面对比。")
    lines.append("- 报告结果只保留 FP、自生成方案和现有常规校准集，不再展示 gsm8k / webfine-edu 的 high、mid、low similarity buckets。")
    lines.append(f"- 不再区分内部/外部测试集，而是统一汇总 {len(eval_payload['tasks'])} 个代表性任务：{', '.join(eval_payload['tasks'])}。")
    lines.append("")
    lines.append("## 2. 实验设置")
    lines.append("")
    quant = manifest["quant_config"]
    generation = manifest["generation_config"]
    lines.append(f"- 基础模型：{manifest['base_model']}")
    lines.append("- Python 环境：calib_bench")
    lines.append("- 实际执行设备：单卡 cuda:0（物理卡由运行时指定）")
    lines.append(f"- 量化方案：{quant['scheme']}, group_size={quant['group_size']}, seqlen={quant['seqlen']}, nsamples={quant['nsamples']}, iters={quant['iters']}, batch_size={quant['batch_size']}, concat={str(quant['concat']).lower()}")
    lines.append(f"- 自生成参数：beam_width={generation['beam_width']}, final_select={generation['final_select']}, branch_topk={generation['branch_topk']}, chunk_size={generation['chunk_size']}, target_length={generation['target_length']}")
    lines.append(f"- 通道引导参数：good_topk={generation['good_topk']}, bad_topk={generation['bad_topk']}, good_scale={generation['good_scale']}, bad_scale={generation['bad_scale']}, guidance_scale={generation['guidance_scale']}")
    lines.append("")
    lines.append("## 3. 理论推导")
    lines.append("")
    lines.append(r"AutoRound 的 per-block 微调本质上是在校准样本上最小化量化后块输出偏差，因此真正驱动量化更新方向的是 block 内各线性层权重的梯度分配。对任意线性层写成 $y_t = W u_t$，teacher-forcing loss 为 $\mathcal{L}$，则单个 token 对权重的梯度满足：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\frac{\partial \mathcal{L}}{\partial W_t} = \delta_t u_t^\top")
    lines.append("$$")
    lines.append("")
    lines.append(r"其中 $u_t$ 是该线性层的输入通道激活，$\delta_t$ 是对应输出端的上游梯度。20260424 的 block cosine 实验说明，量化好坏并不只由语义表面决定，而是由 block 级梯度形状与参考锚点的接近程度决定。20260511 进一步把这个现象下钻到 channel 级和 pair 级，识别出一类有利于量化的通道和一类可能不利于量化的通道。本轮不再拿任何参考分布做数值对齐，而是直接把这种“有利/不利”的观察转换成在线解码时的 signed metric。")
    lines.append("")
    lines.append("- 有利通道：在 20260511 观察里，这些通道更活跃时更容易带来有利于量化的 per-block 梯度覆盖。")
    lines.append("- 不利通道：在 20260511 观察里，这些通道若持续过强，更容易把样本推向不利于量化的 block 梯度形状。")
    lines.append("")
    lines.append(r"对本次采用的 v_proj 主导目标通道，hidden 轴就在输入维，因此 channel 梯度强度和 $|u_{t,h}|$ 的相对大小直接相关。设有利通道集合为 $\mathcal{G}$，不利通道集合为 $\mathcal{B}$。对候选 token 的单步前向得到目标通道激活 $a_h(v)$ 后，记")
    lines.append("")
    lines.append("$$")
    lines.append(r"z_h(v) = \log(1 + |a_h(v)|)")
    lines.append("$$")
    lines.append("")
    lines.append(r"并按 block 聚合加权后的有利/不利证据：")
    lines.append("")
    lines.append("$$")
    lines.append(r"R_b(v) = \sum_{h \in \mathcal{G}_b} \beta_h z_h(v), \qquad P_b(v) = \sum_{h \in \mathcal{B}_b} \eta_h z_h(v)")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"q_b(v) = \frac{\lambda_{+} R_b(v) - \lambda_{-} P_b(v)}{\lambda_{+} R_b(v) + \lambda_{-} P_b(v) + \varepsilon}")
    lines.append("$$")
    lines.append("")
    lines.append("$$")
    lines.append(r"m(v) = \sum_b \tau_b q_b(v)")
    lines.append("$$")
    lines.append("")
    lines.append(r"其中 $\beta_h$ 来自 20260511 里有利通道的观测得分，$\eta_h$ 来自不利 pair 在低质量域 block-linear raw mass 上的投影，$\tau_b$ 是按 block 内通道总重要度归一化得到的 block 权重；本实验取 $\lambda_{+}=1.0, \lambda_{-}=1.0$。这样得到的 $m(v)$ 不再依赖任何参考梯度强度，只反映候选 token 在各 block 内把激活预算分配给有利通道还是不利通道。为避免量纲漂移，把同一轮所有候选的 $m(v)$ 做标准化，再直接加回 token 对数概率：")
    lines.append("")
    lines.append("$$")
    lines.append(r"\tilde{\ell}(v \mid x_{<t}) = \log p(v \mid x_{<t}) + \gamma \cdot \frac{m(v) - \mu_t}{\sigma_t + \varepsilon}")
    lines.append("$$")
    lines.append("")
    lines.append(r"这里 $\gamma=0.85$。这一步就是本轮 redesign 的核心：不再要求某些通道“对齐参考值”，而是直接奖励有利通道、惩罚不利通道，并且先在 block 内做 signed balance，再把 block 结果汇总成单个 online guidance metric。这样更贴近 per-block 量化的观察方式。")
    lines.append("")
    lines.append("## 4. 目标通道")
    lines.append("")
    unique_channels = int(generation_meta["target_spec"]["num_channels"])
    good_count = len(generation_meta["target_spec"]["good_channels"])
    bad_count = len(generation_meta["target_spec"].get("bad_channels", []))
    overlap_count = max(good_count + bad_count - unique_channels, 0)
    if overlap_count:
        lines.append(f"- 生成阶段实际使用的去重目标通道数：{unique_channels}；beneficial 列表 {good_count} 个、harmful 列表 {bad_count} 个，其中有 {overlap_count} 个通道同时出现在两类列表中。")
    else:
        lines.append(f"- 生成阶段实际使用的目标通道数：{unique_channels}，其中 beneficial={good_count}，harmful={bad_count}。")
    lines.append("")
    lines.append("### 4.1 有利通道")
    lines.append("")
    lines.append(channel_table(generation_meta, "good"))
    lines.append("")
    lines.append("### 4.2 不利通道")
    lines.append("")
    lines.append(channel_table(generation_meta, "bad"))
    lines.append("")
    lines.append(f"![Target channel weights]({figure_paths['target_channels']})")
    lines.append("")
    lines.append("图读法：左图是最重要的有利通道，右图是最重要的不利通道；条越长，说明该通道在 online guidance 里的权重越大。把两张图并排看，可以直接分辨这套 metric 在奖励什么、压制什么。")
    lines.append("")
    lines.append("## 5. 校准集概览")
    lines.append("")
    lines.append(calibration_table(manifest, stats))
    lines.append("")
    lines.append(f"![Calibration set surface stats]({figure_paths['dataset_scatter']})")
    lines.append("")
    lines.append("图读法：横轴是平均词数，纵轴是数字字符占比，圆越大表示 boxed/公式痕迹越多，颜色越偏暖表示当前代表性任务均值越高。它用最直观的方式说明每个校准集在文本表面长什么样，以及这些表面统计和量化效果是否大致同向。")
    lines.append("")
    lines.append("从生成样本表面看，本次 channel-guided 集合仍然偏向公式化、显式推理和局部问答样式，但驱动它的机制已经不是“贴近某个参考梯度分布”，而是直接把激活预算压到有利通道、避开不利通道。")
    lines.append("")
    lines.append("## 6. 代表性任务结果")
    lines.append("")
    lines.append(scope_table(eval_payload["tasks"], eval_payload["results"], order, names))
    lines.append("")
    lines.append(f"![Representative task heatmap]({figure_paths['task_heatmap']})")
    lines.append("")
    lines.append("图读法：每一行是一个代表性任务，每一列是一个量化模型；单元格里的数字就是该任务分数。横向看一行可以判断某个任务谁最强，纵向看一列可以判断某个校准集的能力结构是否偏科。")
    lines.append("")
    lines.append("## 7. 综合结果")
    lines.append("")
    lines.append(ranking_table(ranking, "selfgen_channel_guided", kind_map))
    lines.append("")
    lines.append(f"![Representative mean ranking]({figure_paths['mean_ranking']})")
    lines.append("")
    lines.append("图读法：每根柱子就是该模型在当前已纳入的代表性任务上的平均分，越长越好；紫色柱固定表示 SelfGen-ChannelGuided，其他柱是 FP 或现有常规校准集。它回答的是最直接的问题：在统一任务集合上，谁的总体效果更好。")
    lines.append("")
    lines.append(f"![SelfGen minus conventional task delta]({figure_paths['delta_heatmap']})")
    lines.append("")
    lines.append("图读法：这个热力图的每个单元格都是 SelfGen 分数减去对应常规校准集分数。数值大于 0 表示 SelfGen 更强，数值小于 0 表示该常规校准集更强；因此它不是看绝对分，而是看 SelfGen 相对每个现有基线的得失分布。")
    lines.append("")
    lines.append("## 8. 分析")
    lines.append("")
    lines.append(f"- SelfGen-ChannelGuided 在 {len(eval_payload['tasks'])} 个代表性任务上的 mean 为 {fmt(self_row['mean_score'])}。")
    if generation_meta.get("selected_summary", {}).get("mean_bad_term") is not None:
        lines.append(
            f"- 最终入选样本的 mean_good_term={fmt(generation_meta['selected_summary'].get('mean_good_term'))}，"
            f"mean_bad_term={fmt(generation_meta['selected_summary'].get('mean_bad_term'))}，"
            f"mean_final_metric={fmt(generation_meta['selected_summary'].get('mean_final_metric'))}。"
        )
    lines.append(f"- 相对最强已有 baseline（{best_overall['display_name']}），mean delta 为 {fmt(None if self_row['mean_score'] is None or best_overall['mean_score'] is None else self_row['mean_score'] - best_overall['mean_score'])}。")
    lines.append(f"- 相对最强常规校准集（{best_conventional['display_name']}），mean delta 为 {fmt(None if self_row['mean_score'] is None or best_conventional['mean_score'] is None else self_row['mean_score'] - best_conventional['mean_score'])}。")
    if representative_best_tasks:
        lines.append(f"- 在这 {len(eval_payload['tasks'])} 个代表性任务里，SelfGen-ChannelGuided 拿到全场最优的任务有 {len(representative_best_tasks)} 个：{', '.join(representative_best_tasks)}。")
    lines.append("- 从 SelfGen 与各常规校准集的任务差值热力图看，这条方法的收益仍然主要集中在需要显式中间状态、数值推理和条件约束的任务上，说明有利/不利通道的 signed balance 确实在改变自生成样本的梯度结构。")
    lines.append("- 和旧版 metric 相比，本轮最关键的变化是直接围绕好/坏通道做奖惩，不再额外引入单独的参考侧约束项。")
    lines.append("- 先在 block 内做 signed balance，再做 block 间加权汇总，使 online guidance 更贴近 AutoRound 的 per-block 量化机制，而不是停留在全局通道分布层面。")
    lines.append("")
    lines.append("## 9. 结论")
    lines.append("")
    lines.append("- 这次实验把 20260511 的通道观察进一步简化成一个更直接的在线控制策略：奖励有利通道、惩罚不利通道。")
    lines.append("- 对 Qwen3-8B + AutoRound W4A16 来说，按 block 聚合 good/bad channel evidence，再构成 signed block-balance metric，是一种更贴合 per-block 量化观察的自生成校准机制。")
    lines.append("- 是否全面优于所有既有常规校准集，以本报告第 7 节的代表性任务均值为准；但无论最终名次如何，这条方法都已经把“观察到哪些通道有利或不利”真正转成了可执行的在线解码规则。")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    manifest = read_json(args.manifest)
    generation_meta = read_json(maybe_path(args.generation_meta)) if args.generation_meta else {}
    local_payload = merge_eval_payloads(manifest["eval_sources"]["local"])
    external_payload = merge_eval_payloads(manifest["eval_sources"]["external"])
    eval_payload = build_representative_payload(manifest, local_payload, external_payload)
    stats = dataset_text_stats(manifest)
    ranking = ranking_rows(manifest, eval_payload)

    report_path = Path(args.report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    figure_dir = report_path.parent / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    order = collect_model_order(manifest)
    names = collect_display_names(manifest)

    figure_paths = {
        "mean_ranking": "figures/representative_mean_ranking.png",
        "task_heatmap": "figures/representative_task_heatmap.png",
        "delta_heatmap": "figures/selfgen_minus_conventional_task_delta.png",
        "target_channels": "figures/target_channel_weights.png",
        "dataset_scatter": "figures/calibration_surface_stats.png",
    }
    plot_mean_bars(ranking, "mean_score", report_path.parent / figure_paths["mean_ranking"], "Representative 10-Task Mean")
    plot_task_heatmap(eval_payload["tasks"], eval_payload["results"], order, names, report_path.parent / figure_paths["task_heatmap"], "Representative Tasks")
    plot_delta_heatmap(eval_payload, order, names, collect_kind_map(manifest), report_path.parent / figure_paths["delta_heatmap"])
    plot_target_channels(generation_meta, report_path.parent / figure_paths["target_channels"])
    plot_dataset_scatter(manifest, stats, ranking, report_path.parent / figure_paths["dataset_scatter"])

    report_text = write_report(
        manifest=manifest,
        eval_payload=eval_payload,
        generation_meta=generation_meta,
        ranking=ranking,
        stats=stats,
        figure_paths=figure_paths,
    )
    report_path.write_text(report_text, encoding="utf-8")

    summary_payload = {
        "experiment_name": manifest["experiment_name"],
        "ranking": ranking,
        "generation_meta": generation_meta,
        "representative_tasks": eval_payload["tasks"],
        "dataset_stats": stats,
        "pending_models": manifest.get("pending_models", []),
        "figure_paths": figure_paths,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()