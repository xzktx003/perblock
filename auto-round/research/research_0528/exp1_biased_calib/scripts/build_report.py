#!/usr/bin/env python3
"""Build summary report for exp1: biased calibration recovery."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[2]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def extract_scores(eval_data: dict, tasks: list[str]) -> dict[str, dict]:
    results = {}
    for model_name, model_payload in eval_data.get("results", {}).items():
        task_metrics = model_payload.get("task_metrics", {})
        scores = {}
        for task in tasks:
            if task in task_metrics:
                scores[task] = float(task_metrics[task]["primary_score"])
        if scores:
            results[model_name] = {
                "scores": scores,
                "mean": sum(scores.values()) / len(scores) if scores else 0.0,
            }
    return results


def format_table(results: dict[str, dict], tasks: list[str]) -> str:
    header = "| 方法 | " + " | ".join(tasks) + " | **均值** |"
    sep = "|---" * (len(tasks) + 2) + "|"
    rows = [header, sep]
    for name, data in sorted(results.items()):
        scores = data["scores"]
        cells = [f"{scores.get(t, 0.0):.4f}" for t in tasks]
        rows.append(f"| {name} | " + " | ".join(cells) + f" | **{data['mean']:.4f}** |")
    return "\n".join(rows)


def compute_recovery(results: dict[str, dict], model_id: str) -> str:
    lines = []
    baseline_key = f"w4_pile10k_mse"
    if baseline_key not in results:
        return ""

    mse_mean = results[baseline_key]["mean"]
    lines.append(f"\n### {model_id} Recovery Analysis\n")
    lines.append(f"| 校准集 | MSE 均值 | Overlap+HF 均值 | Δ(OHF-MSE) | Recovery? |")
    lines.append("|---|---|---|---|---|")

    for calib in ["pile10k", "gsm8k_math", "arabic"]:
        mse_key = f"w4_{calib}_mse"
        ohf_key = f"w4_{calib}_overlap_hf"
        if mse_key in results and ohf_key in results:
            mse_val = results[mse_key]["mean"]
            ohf_val = results[ohf_key]["mean"]
            delta = ohf_val - mse_val
            recovery = "YES" if delta > 0 else "NO"
            lines.append(f"| {calib} | {mse_val:.4f} | {ohf_val:.4f} | {delta:+.4f} | {recovery} |")

    return "\n".join(lines)


def main():
    exp1_root = RESEARCH_ROOT / "exp1_biased_calib"
    tasks = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge",
             "winogrande", "hellaswag", "piqa", "mathqa"]

    report_lines = ["# Exp1: 有偏校准集下 Overlap+Head Focus 恢复能力实验\n"]
    report_lines.append("## 实验目的\n")
    report_lines.append("验证当校准集存在严重领域偏离时（纯数学题 GSM8K、纯阿拉伯语），")
    report_lines.append("使用 overlap+head_focus metric 对齐输出分布，能否将下游指标拉回至 MSE baseline 水平。\n")

    for model_id in ["qwen3_8b", "qwen35_9b"]:
        eval_file = exp1_root / "results" / model_id / "bit4" / "eval.json"
        eval_data = load_json(eval_file)
        if not eval_data:
            report_lines.append(f"\n## {model_id}: 数据未就绪\n")
            continue

        results = extract_scores(eval_data, tasks)
        report_lines.append(f"\n## {model_id}\n")
        report_lines.append(format_table(results, tasks))
        report_lines.append(compute_recovery(results, model_id))

    output_path = exp1_root / "REPORT.md"
    output_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
