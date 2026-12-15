#!/usr/bin/env python3
"""Run a disjoint, protocol-matched shard of the Qwen3.8-27B SPCR six-task suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import evaluate_six_tasks as evaluator


ALL_TASKS = tuple(evaluator.TASKS)
TASK_LABELS = {
    "arc_challenge": "ARC-Challenge (acc_norm)",
    "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)",
    "lambada_openai": "LAMBADA OpenAI (acc)",
    "piqa": "PIQA (acc)",
    "winogrande": "WinoGrande (acc)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-memory-per-gpu", default="24GiB")
    return parser.parse_args()


def report_path(stamp: str) -> Path:
    project = Path(__file__).resolve().parents[2]
    return project / "report" / f"qwen3_8_27b_spcr_eval_subset_gpu6_{stamp}_实验报告.md"


def write_report(args: argparse.Namespace, payload: dict) -> Path:
    target = report_path(args.stamp)
    if target.exists():
        raise FileExistsError(target)
    rows = []
    for task in args.tasks:
        metric = payload["task_metrics"][task]
        rows.append(
            f"| {TASK_LABELS[task]} | {100 * float(metric['primary_score']):.4f} | "
            f"{int(metric['num_examples'])} |"
        )
    core_path = Path(evaluator.__file__).resolve()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    core_hash = hashlib.sha256(core_path.read_bytes()).hexdigest()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "\n".join(
            [
                f"# Qwen3.8-27B SPCR 六任务并行分片评测（{args.stamp}）",
                "",
                "## 实验目的",
                "",
                "在主评测进行HellaSwag时，使用空闲的一张A100评测尚未开始的LAMBADA、PIQA和WinoGrande；分片结果与同一冻结SPCR模型的主评测合并，避免重复已完成任务。",
                "",
                "## 实验原理",
                "",
                "沿用仓库固定的lm-evaluation-harness 0.4.4任务定义、zero-shot提示、主指标、BF16、batch size 1及原生W3模型。分片只输出指定任务的逐任务指标和样本，完整六任务均分仍以合并后的六项结果计算。",
                "",
                "## 实验步骤",
                "",
                "1. 校验冻结Qwen3.8-27B SPCR模型路径、模型键和互不重叠的任务分片。",
                "2. 在server 28的GPU 6上运行指定三项任务，并保存完整样本与逐任务JSON。",
                "3. 校验每项任务的样本数、主指标和有限数值；分片完成后由合并器并入六任务规范结果。",
                "",
                "## 实验结果",
                "",
                "| 任务 | 主指标准确率(%) | 样本数 |",
                "|---|---:|---:|",
                *rows,
                f"| 分片任务均值（仅作分片校验，不作论文六任务均分） | {100 * float(payload['macro_average_accuracy']):.4f} | — |",
                "",
                "## 实验配置",
                "",
                "| 项目 | 配置 |",
                "|---|---|",
                "| 模型 | Qwen3.8-27B完整SPCR模型；`qwen3_8_27b_spcr_e13_b0p35_g0p55` |",
                "| 数据集 | LAMBADA OpenAI、PIQA、WinoGrande |",
                "| 评测工具 | 仓库评测器；固定lm-evaluation-harness 0.4.4 |",
                f"| 推理参数 | BF16；batch size {args.batch_size}；device_map=auto；max_memory_per_gpu={args.max_memory_per_gpu}；trust_remote_code |",
                f"| GPU | server 28，物理GPU {args.gpu}；A100-SXM4-80GB |",
                f"| 结果JSON | `{args.output.resolve()}` |",
                f"| 逐样本目录 | `{args.samples_dir.resolve()}` |",
                f"| 分片运行器SHA-256 | `{script_hash}` |",
                f"| 评测器SHA-256 | `{core_hash}` |",
                "",
                "## 结果边界",
                "",
                "本文件是三任务分片回执，不替代主六任务汇总。论文均分只在六项任务全部合并、样本数和模型协议校验通过后计算。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return target


def main() -> None:
    args = parse_args()
    if not args.tasks or len(args.tasks) != len(set(args.tasks)):
        raise ValueError("--tasks must contain distinct required task names")
    if not args.output.parent.is_dir():
        raise FileNotFoundError(f"create result root before dispatch: {args.output.parent}")
    if not args.samples_dir.is_absolute() or not args.output.is_absolute():
        raise ValueError("--output and --samples-dir must be absolute paths")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name the requested physical GPU")
    if args.model_key != "qwen3_8_27b_spcr_e13_b0p35_g0p55":
        raise ValueError(f"unexpected model key: {args.model_key}")

    evaluator.TASKS = tuple(args.tasks)
    sys.argv = [
        "evaluate_six_tasks.py",
        "--model", args.model,
        "--model-key", args.model_key,
        "--output", str(args.output),
        "--samples-dir", str(args.samples_dir),
        "--device", "cuda:0",
        "--device-map", "auto",
        "--max-memory-per-gpu", args.max_memory_per_gpu,
        "--dtype", "bfloat16",
        "--batch-size", str(args.batch_size),
        "--trust-remote-code",
    ]
    evaluator.main(evaluator.parse_args())

    payload = json.loads(args.output.read_text(encoding="utf-8"))
    if payload.get("complete") is not True or tuple(payload.get("tasks", ())) != tuple(args.tasks):
        raise RuntimeError("subset evaluation did not finish its declared task set")
    for task in args.tasks:
        result = payload["task_metrics"].get(task, {})
        score = result.get("primary_score")
        examples = result.get("num_examples")
        if score is None or not math.isfinite(float(score)) or not examples:
            raise RuntimeError(f"incomplete metric for {task}: {result}")
        sample_path = args.samples_dir / f"{task}.jsonl"
        if not sample_path.is_file():
            raise RuntimeError(f"sample receipt mismatch for {task}: {sample_path}")
        with sample_path.open(encoding="utf-8") as stream:
            sample_count = sum(1 for _ in stream)
        if sample_count != int(examples):
            raise RuntimeError(f"sample receipt mismatch for {task}: {sample_count} != {examples}")
    target = write_report(args, payload)
    print(json.dumps({"status": "subset_complete", "tasks": args.tasks, "report": str(target)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
