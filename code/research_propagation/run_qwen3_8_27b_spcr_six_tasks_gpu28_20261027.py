#!/usr/bin/env python3
"""Evaluate the frozen Qwen3.8-27B SPCR checkpoint on the six Table 1 tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
CODE = RUNTIME / "code"
RESULTS = CODE / "research_propagation/results/feishu_gaps_20261021"
REPORTS = PROJECT / "report"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
EVALUATOR = PROJECT / "code/research_propagation/evaluate_six_tasks.py"
TASKS = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")
MODEL_KEY = "qwen3_8_27b_spcr_e13_b0p35_g0p55"
LABELS = {
    "arc_challenge": "ARC-Challenge (acc_norm)",
    "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)",
    "lambada_openai": "LAMBADA OpenAI (acc)",
    "piqa": "PIQA (acc)",
    "winogrande": "WinoGrande (acc)",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(
    stamp: str,
    gpus: list[int],
    checkpoint: Path,
    quality_summary: Path,
    accepted_blocks: list[Any],
    result: dict[str, Any],
    output: Path,
) -> Path:
    gpu_slug = "gpu" + "-".join(map(str, gpus))
    report = REPORTS / f"qwen3_8_27b_spcr_six_task_accuracy_{gpu_slug}_{stamp}_实验报告.md"
    metrics = result["task_metrics"]
    rows = [
        f"| {LABELS[task]} | {100 * float(metrics[task]['primary_score']):.4f} | "
        f"{int(metrics[task].get('num_examples') or 0)} |"
        for task in TASKS
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join([
            f"# Qwen3.8-27B SPCR 六任务准确率评测报告（{stamp}）", "",
            "## 实验目的", "",
            "补齐飞书表1中 Qwen3.8-27B SPCR 完整模型的六任务准确率。评测使用已完成质量检查并冻结的 SPCR checkpoint，不重新量化、不重复种子。", "",
            "## 实验原理", "",
            "采用仓库固定的 lm-evaluation-harness 0.4.4 zero-shot 任务定义，逐项计算各数据集的主指标，并对六项准确率进行等权宏平均。", "",
            "## 实验步骤", "",
            "1. 检查 SPCR 质量摘要为 complete、存在已接受候选块，并核验冻结 checkpoint 配置和权重文件。",
            "2. 在分配的 A100 上，以 BF16、batch size 1、device_map=auto 和固定显存上限运行仓库六任务评测器。",
            "3. 保存每项任务的汇总指标和逐样本输出；校验协议版本、任务集合、样本数和宏平均后写入完成回执。", "",
            "## 实验配置", "", "| 项目 | 配置 |", "|---|---|",
            "| 模型 | Qwen3.8-27B SPCR-E13 完整模型 |",
            "| 测试集 | ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA OpenAI、PIQA、WinoGrande |",
            "| 测试工具 | lm-evaluation-harness 0.4.4；仓库 evaluate_six_tasks.py |",
            "| 评测参数 | zero-shot；BF16；batch size 1；device_map=auto；max_memory_per_gpu=24GiB；trust_remote_code |",
            f"| 设备 | server 28，物理 GPU {','.join(map(str, gpus))}；A100 80GB |",
            f"| checkpoint | `{checkpoint}` |",
            f"| 质量摘要 | `{quality_summary}`；accepted blocks={len(accepted_blocks)} |",
            f"| 结果 JSON | `{output}` |", "",
            "## 实验结果", "", "| 任务 | 主指标准确率 (%) | 有效样本数 |", "|---|---:|---:|", *rows,
            f"| **六任务等权宏平均** | **{100 * float(result['macro_average_accuracy']):.4f}** | — |", "",
            "## 结果边界", "",
            "结果仅对应上述冻结 SPCR checkpoint、六个指定数据集与 lm-eval 0.4.4 协议；不据此推断未测任务或其他 checkpoint 的性能。", "",
        ]),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, help="one physical GPU; retained for single-card runs")
    parser.add_argument("--gpus", help="comma-separated physical GPU list, up to six cards")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--quality-summary", required=True, type=Path)
    parser.add_argument("--resume-json", type=Path, help="resume an incomplete six-task result in place")
    parser.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()

    if args.gpu is not None and args.gpus:
        raise ValueError("pass either --gpu or --gpus, not both")
    if args.gpus:
        gpus = [int(value) for value in args.gpus.split(",")]
    elif args.gpu is not None:
        gpus = [args.gpu]
    else:
        raise ValueError("one of --gpu or --gpus is required")
    if not gpus or len(gpus) != len(set(gpus)) or any(gpu < 0 or gpu >= 8 for gpu in gpus):
        raise ValueError(f"invalid server-28 GPU list: {gpus}")
    if len(gpus) > 6:
        raise ValueError("the paper gap-fill queue is limited to six physical GPUs")

    gpu_slug = "gpu" + "-".join(str(gpu) for gpu in gpus)
    output_root = RESULTS / f"qwen3_8_27b_spcr_six_tasks_{gpu_slug}_{args.stamp}"
    output = args.resume_json.resolve() if args.resume_json else output_root / "six_tasks_full.json"
    samples = output_root / "samples"
    log = output_root / "evaluation.log"
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "RUNNING.txt").write_text(
        f"status=running\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        f"gpus={','.join(map(str, gpus))}\ncheckpoint={args.checkpoint}\nquality_summary={args.quality_summary}\n",
        encoding="utf-8",
    )
    try:
        checkpoint = args.checkpoint.resolve()
        summary_path = args.quality_summary.resolve()
        if not PYTHON.is_file() or not EVALUATOR.is_file():
            raise FileNotFoundError("pinned Python environment or six-task evaluator is missing")
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(checkpoint / "config.json")
        if not any(path.is_file() for pattern in ("*.safetensors", "*.bin", "*.pt") for path in checkpoint.glob(pattern)):
            raise FileNotFoundError(f"no model weight files found under {checkpoint}")
        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)
        quality = read_json(summary_path)
        accepted = quality.get("accepted_blocks")
        status = quality.get("status")
        frozen_certificate = (
            status == "certificate_ready"
            and quality.get("accepted_set_frozen") is True
            and quality.get("selection_frozen_before_quality") is True
            and quality.get("quality_metrics_read") is False
            and quality.get("heldout_or_test_read") is False
        )
        if (
            (status != "complete" and not frozen_certificate)
            or not isinstance(accepted, list)
            or not accepted
        ):
            raise RuntimeError("SPCR certificate is incomplete or has no frozen accepted candidate blocks")

        if args.resume_json:
            if not output.is_file():
                raise FileNotFoundError(f"resume JSON is missing: {output}")
            resume_payload = read_json(output)
            if (
                resume_payload.get("model") != str(checkpoint)
                or resume_payload.get("model_key") != MODEL_KEY
                or tuple(resume_payload.get("tasks", [])) != TASKS
                or resume_payload.get("lm_eval_version") != "0.4.4"
                or set(resume_payload.get("task_metrics", {})) != set(TASKS) - {"hellaswag"}
            ):
                raise RuntimeError("resume JSON does not match the frozen model or the expected HellaSwag-only gap")
            samples = Path(resume_payload["samples_dir"])
            if not samples.is_dir():
                raise FileNotFoundError(f"resume sample directory is missing: {samples}")

        reusable_result = summary_path.parent / "quality/quality/final/six_tasks_full.json"
        reusable_samples = reusable_result.parent / "samples"
        reused_from = None
        if reusable_result.is_file() and reusable_samples.is_dir():
            try:
                candidate = read_json(reusable_result)
                metrics = candidate.get("task_metrics") or {}
                if (
                    candidate.get("complete") is True
                    and candidate.get("lm_eval_version") == "0.4.4"
                    and candidate.get("model") == str(checkpoint)
                    and candidate.get("model_key") == MODEL_KEY
                    and tuple(candidate.get("tasks", [])) == TASKS
                    and set(metrics) == set(TASKS)
                    and int(candidate.get("completed_tasks", 0)) == len(TASKS)
                    and all(
                        (reusable_samples / f"{task}.jsonl").is_file()
                        and len((reusable_samples / f"{task}.jsonl").read_text(encoding="utf-8").splitlines())
                        == int(metrics[task].get("num_examples") or 0)
                        for task in TASKS
                    )
                ):
                    if reusable_samples.resolve() != samples.resolve():
                        shutil.copytree(reusable_samples, samples)
                    if reusable_result.resolve() != output.resolve():
                        shutil.copy2(reusable_result, output)
                    reused_from = reusable_result
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                if samples.exists():
                    shutil.rmtree(samples)
                output.unlink(missing_ok=True)

        if reused_from is None:
            gpu_rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                text=True,
            )
            free_mib = {
                int(row.split(",")[0].strip()): int(row.split(",")[1].strip())
                for row in gpu_rows.splitlines() if row.strip()
            }
            unavailable = {gpu: free_mib.get(gpu, 0) for gpu in gpus if free_mib.get(gpu, 0) < 64 * 1024}
            if unavailable:
                raise RuntimeError(f"assigned GPUs do not each have 64 GiB free: {unavailable}")

            env = os.environ.copy()
            env.update({
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
                "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "HF_ENABLE_PARALLEL_LOADING": "false", "HF_PARALLEL_LOADING_WORKERS": "1",
                "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1",
                "PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS": "1", "PERBLOCK_OS_CPU_COUNT_CAP": "1",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONPATH": f"{RUNTIME / 'runtime_site'}:{CODE}:{CODE / 'research_propagation'}"
                + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
            })
            command = [
                str(PYTHON), "-u", str(EVALUATOR), "--model", str(checkpoint),
                "--model-key", MODEL_KEY, "--output", str(output), "--samples-dir", str(samples),
                "--device", "cuda:0", "--device-map", "auto", "--max-memory-per-gpu", "24GiB",
                "--batch-size", "1", "--dtype", "bfloat16", "--trust-remote-code",
            ]
            with log.open("w", encoding="utf-8") as stream:
                stream.write(f"stamp={args.stamp}\ngpus={','.join(map(str, gpus))}\ncheckpoint={checkpoint}\n")
                stream.write(f"quality_summary={summary_path}\ncommand={' '.join(command)}\n")
                stream.flush()
                subprocess.run(command, cwd=RUNTIME, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        else:
            with log.open("w", encoding="utf-8") as stream:
                stream.write(f"reused_complete_six_task_result={reused_from}\n")

        result = read_json(output)
        metrics = result.get("task_metrics") or {}
        if (
            result.get("complete") is not True
            or result.get("lm_eval_version") != "0.4.4"
            or result.get("model") != str(checkpoint)
            or result.get("model_key") != MODEL_KEY
            or tuple(result.get("tasks", [])) != TASKS
            or set(metrics) != set(TASKS)
            or int(result.get("completed_tasks", 0)) != len(TASKS)
        ):
            raise RuntimeError("six-task result is incomplete or differs from the pinned protocol")
        for task in TASKS:
            sample_file = samples / f"{task}.jsonl"
            expected_rows = int(metrics[task].get("num_examples") or 0)
            if not sample_file.is_file() or len(sample_file.read_text(encoding="utf-8").splitlines()) != expected_rows:
                raise RuntimeError(f"sample output is incomplete for {task}")
        computed_macro = sum(float(metrics[task]["primary_score"]) for task in TASKS) / len(TASKS)
        if not math.isclose(float(result.get("macro_average_accuracy")), computed_macro, rel_tol=0, abs_tol=1e-10):
            raise RuntimeError("six-task macro average does not match the per-task metrics")

        report = write_report(args.stamp, gpus, checkpoint, summary_path, accepted, result, output)
        (output_root / "COMPLETED.txt").write_text(
            f"status=complete\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
            f"result={output}\nreport={report}\nquality_summary={summary_path}\n",
            encoding="utf-8",
        )
        (output_root / "RUNNING.txt").unlink(missing_ok=True)
    except Exception as exc:
        (output_root / "FAILED.txt").write_text(
            f"status=failed\nerror={type(exc).__name__}: {exc}\n"
            f"failed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        if not log.exists():
            (output_root / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
