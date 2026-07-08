#!/usr/bin/env python3
"""Build the final combined report for research_0528."""
from __future__ import annotations

import json
from pathlib import Path

RESEARCH_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_file(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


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
                "mean": sum(scores.values()) / len(scores),
            }
    return results


def build_exp1_section(tasks: list[str]) -> str:
    exp1_root = RESEARCH_ROOT / "exp1_biased_calib"
    lines = []
    lines.append("## 实验一：有偏校准集下 Overlap+Head Focus 恢复能力\n")
    lines.append("### 实验设计\n")
    lines.append("- **目标**：验证校准集严重偏离时，overlap+head_focus 能否通过分布对齐将下游指标拉回")
    lines.append("- **校准集**：pile-10k（通用基线）、GSM8K math（纯数学）、Arabic Wikipedia（纯阿拉伯语）")
    lines.append("- **方法**：MSE vs Overlap+HF（τ=1.0, topk=64, head_focus=0.15, 无波峰惩罚）")
    lines.append("- **量化**：W4, group_size=128, iters=200, nsamples=128\n")

    for model_id in ["qwen3_8b", "qwen35_9b"]:
        eval_file = exp1_root / "results" / model_id / "bit4" / "eval.json"
        eval_data = load_json(eval_file)
        if not eval_data:
            lines.append(f"\n### {model_id}: 实验未完成\n")
            continue

        results = extract_scores(eval_data, tasks)
        lines.append(f"\n### {model_id} 结果\n")

        # Summary table
        lines.append("| 校准集 | 方法 | " + " | ".join(tasks) + " | **均值** |")
        lines.append("|---" * (len(tasks) + 3) + "|")

        for calib in ["pile10k", "gsm8k_math", "arabic"]:
            for obj in ["mse", "overlap_hf"]:
                key = f"w4_{calib}_{obj}"
                if key in results:
                    scores = results[key]["scores"]
                    cells = [f"{scores.get(t, 0.0):.4f}" for t in tasks]
                    lines.append(f"| {calib} | {obj} | " + " | ".join(cells) + f" | **{results[key]['mean']:.4f}** |")

        # Recovery analysis
        lines.append(f"\n#### Recovery 分析\n")
        lines.append("| 校准集 | MSE | Overlap+HF | Δ | 结论 |")
        lines.append("|---|---|---|---|---|")
        for calib in ["pile10k", "gsm8k_math", "arabic"]:
            mse_key = f"w4_{calib}_mse"
            ohf_key = f"w4_{calib}_overlap_hf"
            if mse_key in results and ohf_key in results:
                mse_val = results[mse_key]["mean"]
                ohf_val = results[ohf_key]["mean"]
                delta = ohf_val - mse_val
                conclusion = "Overlap 有效" if delta > 0.002 else ("持平" if abs(delta) < 0.002 else "Overlap 无效")
                lines.append(f"| {calib} | {mse_val:.4f} | {ohf_val:.4f} | {delta:+.4f} | {conclusion} |")

    return "\n".join(lines)


def build_exp2_section(tasks: list[str]) -> str:
    exp2_root = RESEARCH_ROOT / "exp2_rkl_loss"
    lines = []
    lines.append("## 实验二：Reverse KL Loss\n")
    lines.append("### 实验设计\n")
    lines.append("- **目标**：用 RKL = q·log(q/p) 替代 overlap 面积作为训练 loss")
    lines.append("- **校准集**：pile-10k（默认）")
    lines.append("- **方法**：MSE vs RKL（topk=64, τ=1.0, clip=1e-8）")
    lines.append("- **量化**：W4, group_size=128, iters=200, nsamples=128\n")

    for model_id in ["qwen3_8b", "qwen35_9b"]:
        eval_file = exp2_root / "results" / model_id / "bit4" / "eval.json"
        eval_data = load_json(eval_file)
        if not eval_data:
            lines.append(f"\n### {model_id}: 实验未完成\n")
            continue

        results = extract_scores(eval_data, tasks)
        lines.append(f"\n### {model_id} 结果\n")

        lines.append("| 方法 | " + " | ".join(tasks) + " | **均值** |")
        lines.append("|---" * (len(tasks) + 2) + "|")

        for key in ["fp", "w4_mse", "w4_rkl"]:
            if key in results:
                scores = results[key]["scores"]
                cells = [f"{scores.get(t, 0.0):.4f}" for t in tasks]
                lines.append(f"| {key} | " + " | ".join(cells) + f" | **{results[key]['mean']:.4f}** |")

        fp_mean = results.get("fp", {}).get("mean", 0)
        mse_mean = results.get("w4_mse", {}).get("mean", 0)
        rkl_mean = results.get("w4_rkl", {}).get("mean", 0)

        lines.append(f"\n#### 对比\n")
        lines.append(f"- RKL vs MSE: {rkl_mean - mse_mean:+.4f}")
        lines.append(f"- RKL vs FP: {rkl_mean - fp_mean:+.4f}")

        if "w4_mse" in results and "w4_rkl" in results:
            wins = sum(1 for t in tasks
                       if results["w4_rkl"]["scores"].get(t, 0) > results["w4_mse"]["scores"].get(t, 0))
            losses = sum(1 for t in tasks
                         if results["w4_rkl"]["scores"].get(t, 0) < results["w4_mse"]["scores"].get(t, 0))
            ties = len(tasks) - wins - losses
            lines.append(f"- 逐任务胜/平/负: {wins}/{ties}/{losses}")

    return "\n".join(lines)


def main():
    tasks = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge",
             "winogrande", "hellaswag", "piqa", "mathqa"]

    report = []
    report.append("# Research 0528: 有偏校准集恢复 & Reverse KL Loss 实验报告\n")
    report.append(f"**日期**: 2026-05-28\n")
    report.append("**模型**: Qwen3-8B, Qwen3.5-9B\n")
    report.append("**量化**: W4A16, group_size=128\n")
    report.append("---\n")

    report.append("## 核心结论\n")
    report.append("（实验完成后自动填充）\n")

    # Check if results exist
    exp1_has_data = any(
        (RESEARCH_ROOT / "exp1_biased_calib" / "results" / m / "bit4" / "eval.json").exists()
        for m in ["qwen3_8b", "qwen35_9b"]
    )
    exp2_has_data = any(
        (RESEARCH_ROOT / "exp2_rkl_loss" / "results" / m / "bit4" / "eval.json").exists()
        for m in ["qwen3_8b", "qwen35_9b"]
    )

    if exp1_has_data or exp2_has_data:
        conclusions = []
        if exp1_has_data:
            for model_id in ["qwen3_8b", "qwen35_9b"]:
                eval_file = RESEARCH_ROOT / "exp1_biased_calib" / "results" / model_id / "bit4" / "eval.json"
                eval_data = load_json(eval_file)
                results = extract_scores(eval_data, tasks)
                for calib in ["gsm8k_math", "arabic"]:
                    mse_key = f"w4_{calib}_mse"
                    ohf_key = f"w4_{calib}_overlap_hf"
                    if mse_key in results and ohf_key in results:
                        delta = results[ohf_key]["mean"] - results[mse_key]["mean"]
                        status = "有效" if delta > 0.002 else "无效"
                        conclusions.append(f"- {model_id} + {calib}: Overlap recovery {status} (Δ={delta:+.4f})")

        if exp2_has_data:
            for model_id in ["qwen3_8b", "qwen35_9b"]:
                eval_file = RESEARCH_ROOT / "exp2_rkl_loss" / "results" / model_id / "bit4" / "eval.json"
                eval_data = load_json(eval_file)
                results = extract_scores(eval_data, tasks)
                mse_mean = results.get("w4_mse", {}).get("mean", 0)
                rkl_mean = results.get("w4_rkl", {}).get("mean", 0)
                if mse_mean > 0:
                    delta = rkl_mean - mse_mean
                    status = "优于 MSE" if delta > 0.001 else ("持平" if abs(delta) < 0.001 else "不如 MSE")
                    conclusions.append(f"- {model_id} RKL: {status} (Δ={delta:+.4f})")

        if conclusions:
            report[-1] = "\n".join(conclusions) + "\n"

    report.append("\n---\n")
    report.append(build_exp1_section(tasks))
    report.append("\n\n---\n\n")
    report.append(build_exp2_section(tasks))

    report.append("\n\n---\n\n")
    report.append("## 方法论说明\n")
    report.append("### Exp1: Overlap Metric 设计\n")
    report.append("- 不使用温度缩放（τ=1.0），直接在原始 softmax 概率上计算\n")
    report.append("- Top-K=64 截取有效概率质量计算面积\n")
    report.append("- Head Focus 正则 (γ=0.15) 强调头部 token 对齐\n")
    report.append("- 不使用波峰惩罚、不使用 rank-weighted\n")
    report.append("\n### Exp2: Reverse KL 设计\n")
    report.append("- $L_{\\text{RKL}} = \\sum_{i=1}^{K} q_{\\pi_i} \\cdot \\log(q_{\\pi_i} / p_{\\pi_i})$\n")
    report.append("- q = student (量化), p = teacher (FP)\n")
    report.append("- Top-K=64 by FP ranking, clip_min=1e-8\n")
    report.append("- 与 exp1 完全独立，使用默认 pile-10k 校准集\n")

    report.append("\n---\n\n")
    report.append("## 产物路径\n\n")
    report.append("| 内容 | 路径 |\n")
    report.append("|------|------|\n")
    report.append("| Exp1 理论 | `exp1_biased_calib/THEORY.md` |\n")
    report.append("| Exp1 结果 | `exp1_biased_calib/results/` |\n")
    report.append("| Exp2 理论 | `exp2_rkl_loss/THEORY.md` |\n")
    report.append("| Exp2 结果 | `exp2_rkl_loss/results/` |\n")
    report.append("| 运行脚本 | `run_all.sh` |\n")

    output_path = RESEARCH_ROOT / "report.md"
    output_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Final report: {output_path}")


if __name__ == "__main__":
    main()
