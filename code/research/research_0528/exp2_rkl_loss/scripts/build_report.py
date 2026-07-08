#!/usr/bin/env python3
"""Build summary report for exp2: RKL loss."""
from __future__ import annotations

import json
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


def main():
    exp2_root = RESEARCH_ROOT / "exp2_rkl_loss"
    tasks = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge",
             "winogrande", "hellaswag", "piqa", "mathqa"]

    report_lines = ["# Exp2: Reverse KL Loss 实验\n"]
    report_lines.append("## 实验目的\n")
    report_lines.append("将训练 loss 从 overlap 面积替换为 Reverse KL: q·log(q/p)，")
    report_lines.append("其中 q 为 student（量化网络）分布，p 为 teacher（FP 网络）分布。")
    report_lines.append("使用默认 pile-10k 校准集，验证 RKL 是否能改善下游任务指标。\n")

    for model_id in ["qwen3_8b", "qwen35_9b"]:
        eval_file = exp2_root / "results" / model_id / "bit4" / "eval.json"
        eval_data = load_json(eval_file)
        if not eval_data:
            report_lines.append(f"\n## {model_id}: 数据未就绪\n")
            continue

        results = extract_scores(eval_data, tasks)
        report_lines.append(f"\n## {model_id}\n")
        report_lines.append(format_table(results, tasks))

        fp_mean = results.get("fp", {}).get("mean", 0)
        mse_mean = results.get("w4_mse", {}).get("mean", 0)
        rkl_mean = results.get("w4_rkl", {}).get("mean", 0)

        report_lines.append(f"\n### 对比\n")
        report_lines.append(f"| 指标 | 值 |")
        report_lines.append(f"|---|---|")
        report_lines.append(f"| FP 均值 | {fp_mean:.4f} |")
        report_lines.append(f"| MSE 均值 | {mse_mean:.4f} |")
        report_lines.append(f"| RKL 均值 | {rkl_mean:.4f} |")
        report_lines.append(f"| RKL vs MSE | {rkl_mean - mse_mean:+.4f} |")
        report_lines.append(f"| RKL vs FP gap | {rkl_mean - fp_mean:+.4f} |")

        # Per-task win/loss
        if "w4_mse" in results and "w4_rkl" in results:
            wins = sum(1 for t in tasks
                       if results["w4_rkl"]["scores"].get(t, 0) > results["w4_mse"]["scores"].get(t, 0))
            losses = sum(1 for t in tasks
                         if results["w4_rkl"]["scores"].get(t, 0) < results["w4_mse"]["scores"].get(t, 0))
            report_lines.append(f"| RKL 胜/负 vs MSE | {wins}/{losses} |")

    output_path = exp2_root / "REPORT.md"
    output_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()
