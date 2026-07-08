#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


RESEARCH_ROOT = Path(__file__).resolve().parents[1]

TASK_LABELS = {
    "agieval": "AGIEval",
    "mmlu": "MMLU",
    "gsm8k": "GSM8K",
    "bbh": "BBH",
    "truthfulqa_mc2": "TruthfulQA MC2",
    "arc_challenge": "ARC Challenge",
}

MODEL_LABELS = {
    "qwen3_8b": "Qwen3-8B",
    "qwen35_9b": "Qwen3.5-9B",
}


def configured_bits(config: dict[str, Any]) -> tuple[int, ...]:
    bit_values = config.get("report_bits", config.get("bits", [4]))
    return tuple(int(bit) for bit in bit_values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the 2026-05-19 RKD report.")
    parser.add_argument("--research-root", default=str(RESEARCH_ROOT))
    parser.add_argument("--report-file", default=str(RESEARCH_ROOT / "report.md"))
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fmt_score(value: Any) -> str:
    if value is None:
        return "待补"
    return f"{float(value):.4f}"


def fmt_metric(value: Any) -> str:
    if value is None:
        return "待补"
    value = float(value)
    abs_value = abs(value)
    if abs_value == 0.0 or (1e-3 <= abs_value < 1e4):
        return f"{value:.4f}"
    return f"{value:.4e}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def relative(path: str | Path, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def discover_manifests(research_root: Path) -> dict[tuple[str, int], dict[str, Any]]:
    manifests: dict[tuple[str, int], dict[str, Any]] = {}
    for manifest_file in sorted((research_root / "results").glob("*/bit*/run_manifest.json")):
        manifest = load_json(manifest_file)
        manifests[(manifest["model_id"], int(manifest["bit"]))] = manifest
    return manifests


def load_eval(manifest: dict[str, Any]) -> dict[str, Any] | None:
    eval_file_value = manifest.get("eval_file")
    if not eval_file_value:
        return None
    eval_file = Path(eval_file_value)
    if eval_file.is_file():
        return load_json(eval_file)
    return None


def load_fp_eval(manifest: dict[str, Any]) -> dict[str, Any] | None:
    fp_eval_file_value = manifest.get("fp_eval_file")
    if not fp_eval_file_value:
        return None
    fp_eval_file = Path(fp_eval_file_value)
    if fp_eval_file.is_file():
        return load_json(fp_eval_file)
    return None


def hidden_error_paths(manifest: dict[str, Any]) -> tuple[Path, Path] | None:
    blockwise_summary_value = manifest.get("blockwise_summary")
    figure_root_value = manifest.get("figure_root")
    if not blockwise_summary_value or not figure_root_value:
        return None
    result_dir = Path(blockwise_summary_value).parent
    figure_root = Path(figure_root_value)
    return result_dir / "blockwise_hidden_error_summary.json", figure_root / "layerwise_hidden_error_comparison.png"


def load_hidden_error_summary(manifest: dict[str, Any]) -> dict[str, Any] | None:
    paths = hidden_error_paths(manifest)
    if paths is None:
        return None
    summary_file, _ = paths
    if summary_file.is_file():
        return load_json(summary_file)
    return None


def task_score(eval_payload: dict[str, Any] | None, model_name: str, task_name: str) -> float | None:
    if eval_payload is None:
        return None
    value = (
        eval_payload.get("results", {})
        .get(model_name, {})
        .get("task_metrics", {})
        .get(task_name, {})
        .get("primary_score")
    )
    if value is None:
        return None
    return float(value)


def complete_score_rows(manifest: dict[str, Any], eval_payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    bit = int(manifest["bit"])
    rows: list[dict[str, Any]] = []
    for task_name in manifest.get("tasks", []):
        fp_score = task_score(eval_payload, "fp", task_name)
        mse_score = task_score(eval_payload, f"w{bit}_mse", task_name)
        method_score = task_score(eval_payload, f"w{bit}_overlap_peak", task_name)
        if fp_score is None or mse_score is None or method_score is None:
            continue
        rows.append(
            {
                "task_name": task_name,
                "fp_score": fp_score,
                "mse_score": mse_score,
                "method_score": method_score,
            }
        )
    return rows


def result_table(manifest: dict[str, Any]) -> str:
    bit = int(manifest["bit"])
    eval_payload = load_eval(manifest)
    fp_eval_payload = load_fp_eval(manifest)
    rows: list[list[str]] = []
    for task_name in manifest.get("tasks", []):
        fp_score = task_score(eval_payload, "fp", task_name)
        if fp_score is None:
            fp_score = task_score(fp_eval_payload, "fp", task_name)
        mse_score = task_score(eval_payload, f"w{bit}_mse", task_name)
        method_score = task_score(eval_payload, f"w{bit}_overlap_peak", task_name)
        rows.append([TASK_LABELS.get(task_name, task_name), fmt_score(fp_score), fmt_score(mse_score), fmt_score(method_score)])
    return markdown_table(["数据集", "FP", "MSE", "Overlap+Head+Peak"], rows)


def task_completion_count(eval_payload: dict[str, Any] | None, model_name: str, tasks: list[str]) -> int:
    return sum(1 for task_name in tasks if task_score(eval_payload, model_name, task_name) is not None)


def missing_tasks(eval_payload: dict[str, Any] | None, model_name: str, tasks: list[str]) -> list[str]:
    return [task_name for task_name in tasks if task_score(eval_payload, model_name, task_name) is None]


def evaluation_progress_table(manifests: dict[tuple[str, int], dict[str, Any]], tasks: list[str], bits: tuple[int, ...]) -> str:
    rows: list[list[str]] = []
    task_count = len(tasks)
    total_cells = task_count * 3
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "0/6", "0/6", "0/6", "0/18", "缺 run_manifest"])
                continue
            fp_payload = load_fp_eval(manifest)
            eval_payload = load_eval(manifest)
            fp_done = task_completion_count(fp_payload, "fp", tasks)
            if fp_done == 0:
                fp_done = task_completion_count(eval_payload, "fp", tasks)
            mse_done = task_completion_count(eval_payload, f"w{bit}_mse", tasks)
            method_done = task_completion_count(eval_payload, f"w{bit}_overlap_peak", tasks)
            filled_cells = fp_done + mse_done + method_done
            if fp_done < task_count:
                status = "FP 评测未完成；bit 评测等待 FP"
            elif 0 < mse_done < task_count or 0 < method_done < task_count:
                status = f"bit 评测进行中（MSE {mse_done}/{task_count}，新方法 {method_done}/{task_count}）"
            elif mse_done < task_count or method_done < task_count:
                status = "FP 已完成；bit 评测待补"
            else:
                status = "六任务已完成"
            rows.append(
                [
                    MODEL_LABELS.get(model_id, model_id),
                    f"W{bit}",
                    f"{fp_done}/{task_count}",
                    f"{mse_done}/{task_count}",
                    f"{method_done}/{task_count}",
                    f"{filled_cells}/{total_cells}",
                    status,
                ]
            )
    return markdown_table(["模型", "Bit", "FP", "MSE", "Overlap+Head+Peak", "表格已填", "状态"], rows)


def missing_gap_table(manifests: dict[tuple[str, int], dict[str, Any]], tasks: list[str], bits: tuple[int, ...]) -> str:
    rows: list[list[str]] = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "FP", "待生成 run_manifest", "0/6"])
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "MSE", "待生成 run_manifest", "0/6"])
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "Overlap+Head+Peak", "待生成 run_manifest", "0/6"])
                continue
            fp_payload = load_fp_eval(manifest)
            eval_payload = load_eval(manifest)
            methods = [
                ("FP", fp_payload if fp_payload is not None else eval_payload, "fp"),
                ("MSE", eval_payload, f"w{bit}_mse"),
                ("Overlap+Head+Peak", eval_payload, f"w{bit}_overlap_peak"),
            ]
            for method_label, payload, model_name in methods:
                remaining = missing_tasks(payload, model_name, tasks)
                remaining_label = "全部完成" if not remaining else "、".join(TASK_LABELS.get(task_name, task_name) for task_name in remaining)
                rows.append(
                    [
                        MODEL_LABELS.get(model_id, model_id),
                        f"W{bit}",
                        method_label,
                        remaining_label,
                        f"{len(tasks) - len(remaining)}/{len(tasks)}",
                    ]
                )
    return markdown_table(["模型", "Bit", "方法", "未完成任务", "已完成"], rows)


def fmt_metric(value: Any) -> str:
    if value is None:
        return "待补"
    return f"{float(value):.4f}"


def output_overlap_table(manifests: dict[tuple[str, int], dict[str, Any]], bits: tuple[int, ...]) -> str:
    rows: list[list[str]] = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "待补", "待补", "待补"])
                continue
            summary_file = Path(manifest.get("overlap_summary_file", ""))
            if not summary_file.is_file():
                rows.append([MODEL_LABELS.get(model_id, model_id), f"W{bit}", "待补", "待补", "待补"])
                continue
            aggregate = load_json(summary_file).get("aggregate", {})
            mse_metrics = aggregate.get(f"w{bit}_mse", {})
            method_metrics = aggregate.get(f"w{bit}_overlap_peak", {})
            mse_overlap = mse_metrics.get("overlap_mean")
            method_overlap = method_metrics.get("overlap_mean")
            delta = None
            if mse_overlap is not None and method_overlap is not None:
                delta = float(method_overlap) - float(mse_overlap)
            rows.append(
                [
                    MODEL_LABELS.get(model_id, model_id),
                    f"W{bit}",
                    fmt_metric(mse_overlap),
                    fmt_metric(method_overlap),
                    fmt_metric(delta),
                ]
            )
    return markdown_table(["模型", "Bit", "MSE overlap", "新方法 overlap", "Δ overlap"], rows)


def probe_overlap_summaries(manifests: dict[tuple[str, int], dict[str, Any]], bits: tuple[int, ...]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                continue
            summary_file = Path(manifest.get("overlap_summary_file", ""))
            if not summary_file.is_file():
                continue
            aggregate = load_json(summary_file).get("aggregate", {})
            mse_metrics = aggregate.get(f"w{bit}_mse", {})
            method_metrics = aggregate.get(f"w{bit}_overlap_peak", {})
            mse_overlap = mse_metrics.get("overlap_mean")
            method_overlap = method_metrics.get("overlap_mean")
            if mse_overlap is None or method_overlap is None:
                continue
            summaries.append(
                {
                    "model_id": model_id,
                    "bit": bit,
                    "mse_overlap": float(mse_overlap),
                    "method_overlap": float(method_overlap),
                    "delta": float(method_overlap) - float(mse_overlap),
                    "mse_top1": mse_metrics.get("top1_match_rate"),
                    "method_top1": method_metrics.get("top1_match_rate"),
                }
            )
    return summaries


def fp_progress_summaries(manifests: dict[tuple[str, int], dict[str, Any]], tasks: list[str], bits: tuple[int, ...]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        fp_payload = None
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                continue
            fp_payload = load_fp_eval(manifest)
            if fp_payload is not None:
                break
        if fp_payload is None:
            continue
        completed_scores = []
        for task_name in tasks:
            score = task_score(fp_payload, "fp", task_name)
            if score is not None:
                completed_scores.append(float(score))
        if not completed_scores:
            continue
        summaries.append(
            {
                "model_id": model_id,
                "tasks_done": len(completed_scores),
                "mean_score": sum(completed_scores) / len(completed_scores),
            }
        )
    return summaries


def partial_quant_summaries(manifests: dict[tuple[str, int], dict[str, Any]], tasks: list[str], bits: tuple[int, ...]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                continue
            eval_payload = load_eval(manifest)
            if eval_payload is None:
                continue
            for model_name, method_label in ((f"w{bit}_mse", "MSE"), (f"w{bit}_overlap_peak", "Overlap+Head+Peak")):
                task_metrics = eval_payload.get("results", {}).get(model_name, {}).get("task_metrics", {})
                available_rows: list[dict[str, Any]] = []
                for task_name in tasks:
                    metrics = task_metrics.get(task_name)
                    if not metrics or metrics.get("primary_score") is None:
                        continue
                    score = float(metrics["primary_score"])
                    gap_vs_fp = metrics.get("gap_vs_fp")
                    available_rows.append(
                        {
                            "task_name": task_name,
                            "score": score,
                            "gap_vs_fp": None if gap_vs_fp is None else float(gap_vs_fp),
                        }
                    )
                if not available_rows:
                    continue
                gaps = [row["gap_vs_fp"] for row in available_rows if row["gap_vs_fp"] is not None]
                summaries.append(
                    {
                        "model_id": model_id,
                        "bit": bit,
                        "method_label": method_label,
                        "tasks_done": len(available_rows),
                        "mean_score": sum(row["score"] for row in available_rows) / len(available_rows),
                        "mean_gap_vs_fp": None if not gaps else sum(gaps) / len(gaps),
                        "best_row": max(available_rows, key=lambda row: row["gap_vs_fp"] if row["gap_vs_fp"] is not None else float("-inf")),
                        "worst_row": min(available_rows, key=lambda row: row["gap_vs_fp"] if row["gap_vs_fp"] is not None else float("inf")),
                    }
                )
    return summaries


def mean_row(manifest: dict[str, Any]) -> str:
    bit = int(manifest["bit"])
    eval_payload = load_eval(manifest)
    if eval_payload is None:
        return "平均分待实验结束后补充。"
    tasks = manifest.get("tasks", [])
    completed = complete_score_rows(manifest, eval_payload)
    if not completed:
        return "平均分待实验结束后补充。"
    fp_values = [row["fp_score"] for row in completed]
    mse_values = [row["mse_score"] for row in completed]
    method_values = [row["method_score"] for row in completed]
    fp_mean = sum(fp_values) / len(fp_values)
    mse_mean = sum(mse_values) / len(mse_values)
    method_mean = sum(method_values) / len(method_values)
    prefix = "六任务平均" if len(completed) == len(tasks) else f"已完成 {len(completed)}/{len(tasks)} 个任务平均"
    return f"{prefix}：FP {fp_mean:.4f}，MSE {mse_mean:.4f}，Overlap+Head+Peak {method_mean:.4f}，相对 MSE {method_mean - mse_mean:+.4f}。"


def summarize_manifest(manifest: dict[str, Any]) -> dict[str, Any] | None:
    bit = int(manifest["bit"])
    eval_payload = load_eval(manifest)
    if eval_payload is None:
        return None

    tasks = manifest.get("tasks", [])
    completed = complete_score_rows(manifest, eval_payload)
    if len(completed) != len(tasks):
        return None

    fp_values = []
    mse_values = []
    method_values = []
    wins = 0
    losses = 0
    ties = 0
    per_task_deltas: list[tuple[str, float]] = []
    for row in completed:
        delta = row["method_score"] - row["mse_score"]
        fp_values.append(row["fp_score"])
        mse_values.append(row["mse_score"])
        method_values.append(row["method_score"])
        task_name = row["task_name"]
        per_task_deltas.append((task_name, delta))
        if delta > 1e-12:
            wins += 1
        elif delta < -1e-12:
            losses += 1
        else:
            ties += 1

    return {
        "model_id": manifest["model_id"],
        "bit": bit,
        "fp_mean": sum(fp_values) / len(fp_values),
        "mse_mean": sum(mse_values) / len(mse_values),
        "method_mean": sum(method_values) / len(method_values),
        "delta_vs_mse": sum(method_values) / len(method_values) - sum(mse_values) / len(mse_values),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "best_task": max(per_task_deltas, key=lambda item: item[1]),
        "worst_task": min(per_task_deltas, key=lambda item: item[1]),
    }


def experimental_conclusion_lines(
    manifests: dict[tuple[str, int], dict[str, Any]],
    tasks: list[str],
    bits: tuple[int, ...],
) -> list[str]:
    summaries = []
    total_groups = len(bits) * 2
    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in bits:
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                continue
            summary = summarize_manifest(manifest)
            if summary is not None:
                summaries.append(summary)

    if not summaries:
        fp_summaries = fp_progress_summaries(manifests, tasks, bits)
        probe_summaries = probe_overlap_summaries(manifests, bits)
        quant_summaries = partial_quant_summaries(manifests, tasks, bits)

        if not fp_summaries and not probe_summaries and not quant_summaries:
            return [f"完整实验结论待当前 {total_groups} 组 W4 评测完成后补充。", ""]

        lines = ["当前还没有 6/6 全量量化组，但已有足够的阶段性证据可用于判断方向。"]

        if fp_summaries:
            fp_parts = [
                f"{MODEL_LABELS.get(summary['model_id'], summary['model_id'])} 已落盘 {summary['tasks_done']}/{len(tasks)}，当前均值 {summary['mean_score']:.4f}"
                for summary in fp_summaries
            ]
            lines.append("FP 基线：" + "；".join(fp_parts) + "。")

        if probe_summaries:
            positive_count = sum(1 for summary in probe_summaries if summary["delta"] > 1e-12)
            best_probe = max(probe_summaries, key=lambda summary: summary["delta"])
            worst_probe = min(probe_summaries, key=lambda summary: summary["delta"])
            lines.append(
                "Probe overlap 侧，"
                f"{positive_count}/{len(probe_summaries)} 组相对 MSE 为正；"
                f"最好的是 {MODEL_LABELS.get(best_probe['model_id'], best_probe['model_id'])} W{best_probe['bit']} {best_probe['delta']:+.4f}，"
                f"最差的是 {MODEL_LABELS.get(worst_probe['model_id'], worst_probe['model_id'])} W{worst_probe['bit']} {worst_probe['delta']:+.4f}。"
            )

        if quant_summaries:
            lead_summary = max(quant_summaries, key=lambda summary: (summary["tasks_done"], summary["mean_gap_vs_fp"] or float("-inf")))
            if lead_summary["tasks_done"] == 1:
                only_row = lead_summary["best_row"]
                gap_text = "待补" if only_row["gap_vs_fp"] is None else f"{only_row['gap_vs_fp']:+.4f}"
                lines.append(
                    "当前首个下游量化结果来自 "
                    f"{MODEL_LABELS.get(lead_summary['model_id'], lead_summary['model_id'])} W{lead_summary['bit']} {lead_summary['method_label']} 的 "
                    f"{TASK_LABELS.get(only_row['task_name'], only_row['task_name'])}：得分 {only_row['score']:.4f}，相对 FP {gap_text}。"
                )
            else:
                mean_gap_text = "待补" if lead_summary["mean_gap_vs_fp"] is None else f"{lead_summary['mean_gap_vs_fp']:+.4f}"
                lines.append(
                    "当前已落下游量化结果中，覆盖最多的是 "
                    f"{MODEL_LABELS.get(lead_summary['model_id'], lead_summary['model_id'])} W{lead_summary['bit']} {lead_summary['method_label']}："
                    f"已完成 {lead_summary['tasks_done']}/{len(tasks)}，当前均值 {lead_summary['mean_score']:.4f}，相对 FP {mean_gap_text}。"
                )
            lines.extend(
                [
                    "",
                    markdown_table(
                        ["模型", "Bit", "方法", "已完成任务", "当前均值", "相对FP均值差"],
                        [
                            [
                                MODEL_LABELS.get(summary["model_id"], summary["model_id"]),
                                f"W{summary['bit']}",
                                summary["method_label"],
                                f"{summary['tasks_done']}/{len(tasks)}",
                                f"{summary['mean_score']:.4f}",
                                "待补" if summary["mean_gap_vs_fp"] is None else f"{summary['mean_gap_vs_fp']:+.4f}",
                            ]
                            for summary in quant_summaries
                        ],
                    ),
                    "",
                ]
            )

        lines.append("阶段性结论：当前报告只跟踪 W4。后续判断就看这两组 W4 结果能否在剩余任务上继续把最终输出 overlap 优势转成下游精度优势。")
        lines.append("")
        return lines

    overall_delta = sum(summary["delta_vs_mse"] for summary in summaries) / len(summaries)
    positive_count = sum(1 for summary in summaries if summary["delta_vs_mse"] > 1e-12)
    best_summary = max(summaries, key=lambda summary: summary["delta_vs_mse"])
    worst_summary = min(summaries, key=lambda summary: summary["delta_vs_mse"])
    lines = [
        f"已完成 {len(summaries)}/{total_groups} 组完整评测；完成组的 Overlap+Head+Peak 相对 MSE 平均变化为 {overall_delta:+.4f}，其中 {positive_count}/{len(summaries)} 组均值优于 MSE。",
        f"当前最明显收益出现在 {MODEL_LABELS.get(best_summary['model_id'], best_summary['model_id'])} W{best_summary['bit']}：六任务均值相对 MSE {best_summary['delta_vs_mse']:+.4f}，任务胜负为 {best_summary['wins']} 胜/{best_summary['losses']} 负/{best_summary['ties']} 平。",
        f"当前最弱组是 {MODEL_LABELS.get(worst_summary['model_id'], worst_summary['model_id'])} W{worst_summary['bit']}：六任务均值相对 MSE {worst_summary['delta_vs_mse']:+.4f}。",
        "",
        markdown_table(
            ["模型", "Bit", "MSE均值", "Overlap+Head+Peak均值", "相对MSE", "胜/负/平"],
            [
                [
                    MODEL_LABELS.get(summary["model_id"], summary["model_id"]),
                    f"W{summary['bit']}",
                    f"{summary['mse_mean']:.4f}",
                    f"{summary['method_mean']:.4f}",
                    f"{summary['delta_vs_mse']:+.4f}",
                    f"{summary['wins']}/{summary['losses']}/{summary['ties']}",
                ]
                for summary in summaries
            ],
        ),
        "",
    ]
    return lines


def figure_lines(manifests: dict[tuple[str, int], dict[str, Any]], research_root: Path) -> list[str]:
    lines: list[str] = []
    high_bit_advantage_figure = research_root / "figures" / "w4_objective_summary_combined.png"
    ablation_figure = research_root / "figures" / "qwen3_8b" / "bit4_ablation" / "average_overlap.png"
    qwen35_supplement_figure = research_root / "figures" / "qwen35_9b" / "bit4_ablation" / "average_overlap.png"
    qwen35_full_ablation_figure: Path | None = None

    qwen35_manifest = manifests.get(("qwen35_9b", 4))
    if qwen35_manifest is not None:
        qwen35_overlap_summary = Path(qwen35_manifest["overlap_summary_file"])
        if qwen35_overlap_summary.is_file():
            qwen35_payload = load_json(qwen35_overlap_summary)
            qwen35_average_figure = Path(qwen35_payload.get("average_figure", ""))
            if len(qwen35_payload.get("compare_models", [])) >= 4 and qwen35_average_figure.is_file():
                qwen35_full_ablation_figure = qwen35_average_figure

    primary_manifest = manifests.get(("qwen3_8b", 4))
    if primary_manifest is not None:
        if high_bit_advantage_figure.is_file():
            lines.append(
                "首图把两个模型的 W4 放到同一张图里：每个柱子都是该目标函数和 FP 最终输出分布的平均 overlap，越高越好。先用它快速判断哪一类目标函数更值得继续追。"
            )
            lines.append("")
            lines.append(f"![W4 combined objective summary]({relative(high_bit_advantage_figure, research_root)})")
            lines.append("")

        if ablation_figure.is_file():
            lines.append(
                "第二张图专门看 Qwen3-8B W4 的 ablation：四格按 MSE、Overlap、Overlap+Head Focus、Overlap+Head Focus+Peak 排开；每一格都只看该方法与同一条 FP 曲线构成的重叠区域。"
            )
            lines.append("")
            lines.append(f"![Qwen3-8B W4 ablation overlap]({relative(ablation_figure, research_root)})")
            lines.append("")
            lines.append("说明：当前中间两格先使用现有 W4 ablation checkpoint 生成，用来先看增量项的形状变化；0519 同口径 ablation 补跑完成后会自动替换。")
            lines.append("")

            if qwen35_full_ablation_figure is not None:
                lines.append(
                    "补充图再看 Qwen3.5-9B W4：四格现在也已经补齐为 MSE、Overlap、Overlap+Head Focus、Overlap+Head Focus+Peak，可直接和 8B 按同一口径对照。"
                )
                lines.append("")
                lines.append(f"![Qwen3.5-9B W4 ablation overlap]({relative(qwen35_full_ablation_figure, research_root)})")
                lines.append("")
            elif qwen35_supplement_figure.is_file():
                lines.append(
                    "补充图再看 Qwen3.5-9B W4：当前 0519 已落盘的只有 MSE 和 Overlap+Head Focus+Peak，因此先用双面板补齐同风格对比。"
                )
                lines.append("")
                lines.append(f"![Qwen3.5-9B W4 supplement overlap]({relative(qwen35_supplement_figure, research_root)})")
                lines.append("")
                lines.append("说明：Qwen3.5-9B 的纯 Overlap 与 Overlap+Head Focus 仍在补跑，落盘后这里再扩成同口径四宫格。")
                lines.append("")
            return lines

        overlap_summary = Path(primary_manifest["overlap_summary_file"])
        if overlap_summary.exists():
            payload = load_json(overlap_summary)
            objective_summary_figure = Path(payload.get("objective_summary_figure", ""))
            average_figure = Path(payload.get("average_figure", ""))
            if objective_summary_figure.is_file():
                lines.append(
                    "首图只回答一个问题：在同一组 probe prompts 上，哪种目标函数让最终输出分布更接近 FP。柱越高，说明整网最终输出和 FP 的平均 overlap 越大。"
                )
                lines.append("")
                lines.append(f"![Qwen3-8B W4 objective summary]({relative(objective_summary_figure, research_root)})")
                lines.append("")
            if average_figure.is_file():
                lines.append(
                    "第二张图给出同一口径下的分面图：当前每一格对应一个已经落盘的量化目标函数；阴影面积就是该方法与 FP 的 overlap，标题直接写 overlap 百分比。中间 ablation 模型补齐后，这里会自然扩成四宫格。"
                )
                lines.append("")
                lines.append(f"![Qwen3-8B W4 output overlap]({relative(average_figure, research_root)})")
                lines.append("")

    if not lines:
        lines.append("重点图待实验完成后补充。")
        lines.append("")
    return lines


def build_report(research_root: Path) -> str:
    config = load_json(research_root / "EXPERIMENT_CONFIG.json")
    manifests = discover_manifests(research_root)
    tasks = config["tasks"]
    visible_bits = configured_bits(config)
    objective = config["objective"]
    quant = config["quantization"]
    lines: list[str] = [
        "# 2026-05-19 输出分布重叠 + 异常波峰惩罚实验报告",
        "",
        "## 核心结论",
        "",
        "本轮方法把主目标固定为逐层 block 输出经最终 norm + LM head 投影后的 next-token 分布重叠面积最大化。MSE 只作为对照基线，不再作为新方法的正则项。新方法在主重叠面积上叠加两个辅助约束：head-focus 让前排高概率 token 的局部重叠更强，abnormal-peak 惩罚量化分布中相对 FP 异常抬高的波峰。",
        "",
        "当前报告只保留 W4，并且只比较三列：FP、原始 MSE 目标、Overlap+Head+Peak 新目标。若某些实验仍在运行，对应位置保持“待补”。",
        "",
        "## 理论定义",
        "",
        "设第 l 层 block 的浮点输出为 h_l，量化输出为 h'_l。为了让目标函数贴近最终解码行为，先复用模型最终 RMSNorm/LayerNorm 和 LM head，把二者映射为 logits：",
        "",
        "$$z_l = W_{head} Norm(h_l), \quad z'_l = W_{head} Norm(h'_l)$$",
        "",
        "再用温度 tau 得到概率分布：",
        "",
        "$$p_l = softmax(z_l / tau), \quad q_l = softmax(z'_l / tau)$$",
        "",
        "主目标不是 hidden-state MSE，而是在 FP 排序下比较两条概率曲线的重叠面积。令 pi_l 是按 p_l 从大到小排序后的 token 索引，取前 K 个显式 rank，尾部合并成一个 bucket：",
        "",
        "$$O_l = \sum_{i=1}^{K} min(p_{l,\pi_i}, q_{l,\pi_i}) + min(1 - \sum_{i=1}^{K} p_{l,\pi_i}, 1 - \sum_{i=1}^{K} q_{l,\pi_i})$$",
        "",
        "主损失为：",
        "",
        "$$L_{overlap} = 1 - mean_l(O_l)$$",
        "",
        "这个定义保留了 0518 的核心观察：图上真正需要处理的是 FP 和量化输出分布不一致时冒出来的几个波峰，而不是长尾上大量低概率 token 的细碎差异。",
        "",
        "## Head-Focus 项",
        "",
        "head-focus 项只看 FP 分布最前面的 H 个 token，并使用更小的显示/训练温度 tau_h 重新归一化，让高概率区域的错位在 loss 中更明显：",
        "",
        r"$$\tilde{p}_{l,i} = \frac{p_{l,\pi_i}^{1/tau_h}}{\sum_{j=1}^{H} p_{l,\pi_j}^{1/tau_h}}, \quad \tilde{q}_{l,i} = \frac{q_{l,\pi_i}^{1/tau_h}}{\sum_{j=1}^{H} q_{l,\pi_j}^{1/tau_h}}$$",
        "",
        r"$$L_{head} = 1 - \sum_{i=1}^{H} min(\tilde{p}_{l,i}, \tilde{q}_{l,i})$$",
        "",
        "它的作用是避免主 overlap 在尾部 bucket 较大时掩盖前排 token 的 rank/质量变化。",
        "",
        "## 异常波峰惩罚项",
        "",
        "0518 的图里最有信息量的不是整体曲线平移，而是量化分布在 FP 没有峰的位置突然长出局部高峰。为此，新项不再用 MSE anchor，而是直接扫描量化分布自身的 top-P token：",
        "",
        r"$$A_l = \sum_{j \in TopP(q_l)} ReLU(q_{l,j} - p_{l,j}) \cdot \frac{ReLU(q_{l,j} - p_{l,j})}{max(q_{l,j}, \epsilon)}$$",
        "",
        "前半部分惩罚多出来的概率质量，后半部分让“相对异常”的尖峰更重；如果量化峰本身也被 FP 支持，则惩罚很小。最终新目标为：",
        "",
        "$$L = w_l L_{overlap} + \gamma L_{head} + \eta A_l$$",
        "",
        "其中 w_l 来自 MSE baseline 的逐层 FP-vs-quant overlap 缺口，缺口越大的层权重越高；本轮不使用 MSE regularization。",
        "",
        "## 实验设置",
        "",
        f"- 模型：{config['models']['qwen3_8b']}；{config['models']['qwen35_9b']}",
        f"- bit：{', '.join('W' + str(bit) for bit in visible_bits)}",
        f"- 任务：{', '.join(TASK_LABELS.get(task, task) for task in tasks)}",
        f"- AutoRound：group_size={quant['group_size']}，seqlen={quant['seqlen']}，nsamples={quant['nsamples']}，iters={quant['iters']}，batch_size={quant['batch_size']}",
        f"- 主 overlap：temperature={objective['temperature']}，topk={objective['topk']}，num_positions={objective['num_positions']}",
        f"- head-focus：weight={objective['head_focus_regularization']}，topk={objective['head_focus_topk']}，temperature={objective['head_focus_temperature']}",
        f"- abnormal-peak：weight={objective['abnormal_peak_regularization']}，topk={objective['abnormal_peak_topk']}，temperature={objective['abnormal_peak_temperature']}",
        "- GPU 策略：0 号卡优先跑 Qwen3.5-9B W4，7 号卡优先跑 Qwen3-8B W4；W2/W3 已从当前计划中移除。",
        "",
        "## 重点图",
        "",
    ]
    lines.extend(figure_lines(manifests, research_root))
    lines.extend(
        [
            "## 当前进度",
            "",
            "lm-eval 精度分数只有在每个顶层任务完成并写入 JSON 后才填表；截至本次生成，尚未落盘的单元继续显示为“待补”。",
            "",
            evaluation_progress_table(manifests, tasks, visible_bits),
            "",
            "## 未完成缺口",
            "",
            "下表直接列出每个模型/bit/方法当前还缺哪些顶层任务，用于补跑和收集时快速定位剩余空格。",
            "",
            missing_gap_table(manifests, tasks, visible_bits),
            "",
            "## 已完成输出分布分析",
            "",
            "下表来自每组已完成的 probe prompt 输出分布 overlap 摘要，不是六任务 lm-eval 精度。它可用于先判断新目标相对 MSE 是否改善了最终输出分布重叠。",
            "",
            output_overlap_table(manifests, visible_bits),
            "",
        ]
    )
    lines.extend(["## 结果表格", ""])

    for model_id in ("qwen3_8b", "qwen35_9b"):
        for bit in visible_bits:
            label = MODEL_LABELS.get(model_id, model_id)
            lines.extend([f"### {label} W{bit}", ""])
            manifest = manifests.get((model_id, bit))
            if manifest is None:
                placeholder = {"model_id": model_id, "bit": bit, "tasks": tasks, "eval_file": ""}
                lines.append(result_table(placeholder))
                lines.append("")
                lines.append("平均分待实验结束后补充。")
            else:
                lines.append(result_table(manifest))
                lines.append("")
                lines.append(mean_row(manifest))
            lines.append("")

    lines.extend(["## 实验结论", ""])
    lines.extend(experimental_conclusion_lines(manifests, tasks, visible_bits))

    lines.extend(
        [
            "## 待观察点",
            "",
            "1. 如果新目标在 W4 上稳定优于 MSE，说明 overlap 系目标确实能把最终输出分布优势转化成更稳定的下游收益。",
            "2. 如果 TruthfulQA MC2 或 ARC Challenge 收益明显，说明头部分布质量和异常波峰抑制对选择题式评测更敏感。",
            "3. 如果某个模型在 W4 上仍然不如 MSE，下一步优先检查 block weight 上限和 head-focus / peak 项的权重比例。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    research_root = Path(args.research_root).resolve()
    report_file = Path(args.report_file)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(build_report(research_root) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()