#!/usr/bin/env python3
"""Resume the pinned, incomplete Qwen3-32B SPCR six-task result on server 28."""

from __future__ import annotations

import argparse
import json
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
ROOT = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418"
FINAL = ROOT / "quality/quality/final"
CHECKPOINT = FINAL / "model"
OUTPUT = FINAL / "six_tasks_full_lm_eval_0_4_4.json"
SAMPLES = FINAL / "samples_lm_eval_0_4_4"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
EVALUATOR = CODE / "research_propagation/evaluate_six_tasks.py"
TASKS = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_prior(payload: dict[str, Any]) -> None:
    expected = {
        "model": str(CHECKPOINT),
        "model_key": "qwen3_32b_spcr_e13_b0p35_g0p60",
        "tasks": list(TASKS),
        "lm_eval_version": "0.4.4",
        "loader": "transformers",
        "device_map": "auto",
        "max_memory_per_gpu": "24GiB",
        "dtype": "bfloat16",
        "batch_size": 1,
        "samples_dir": str(SAMPLES.resolve()),
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise RuntimeError(f"pinned partial result mismatch for {key}: {payload.get(key)!r} != {value!r}")
    metrics = payload.get("task_metrics") or {}
    if not metrics or any(task not in TASKS for task in metrics):
        raise RuntimeError(f"unexpected pre-existing tasks in pinned result: {sorted(metrics)}")
    for task in metrics:
        sample_file = SAMPLES / f"{task}.jsonl"
        expected_rows = int(metrics[task].get("num_examples") or 0)
        if not sample_file.is_file() or len(sample_file.read_text(encoding="utf-8").splitlines()) != expected_rows:
            raise RuntimeError(f"partial result has incomplete samples for {task}: {sample_file}")


def write_report(stamp: str, gpu: int, payload: dict[str, Any], prior_tasks: set[str], prior_gpu: str) -> Path:
    report = PROJECT / "report" / f"qwen3_32b_spcr_six_task_resume_{stamp}_实验报告.md"
    metrics = payload["task_metrics"]
    labels = {
        "arc_challenge": "ARC-Challenge (acc_norm)",
        "arc_easy": "ARC-Easy (acc_norm)",
        "hellaswag": "HellaSwag (acc_norm)",
        "lambada_openai": "LAMBADA OpenAI (acc)",
        "piqa": "PIQA (acc)",
        "winogrande": "WinoGrande (acc)",
    }
    rows = []
    for task in TASKS:
        source = f"复用此前 GPU {prior_gpu} 的 pinned 结果" if task in prior_tasks else f"本轮 GPU {gpu}"
        rows.append(f"| {labels[task]} | {100 * float(metrics[task]['primary_score']):.4f} | {source} |")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join([
            f"# Qwen3-32B SPCR 六任务准确率续测报告（{stamp}）", "",
            "## 实验目的", "",
            "补齐 Qwen3-32B SPCR checkpoint 的六任务主表准确率。复用已完成且与 lm-eval 0.4.4 配置一致的前两项任务，只续测剩余任务，不重复种子、不重新量化。", "",
            "## 实验原理", "",
            "按固定 lm-evaluation-harness 0.4.4 zero-shot 任务定义计算 ARC、HellaSwag、LAMBADA、PIQA 与 WinoGrande 的主指标，并对六个任务的准确率作等权宏平均。评测器逐任务保存 JSON 和逐样本输出，已有任务从同一 pinned 汇总中恢复。", "",
            "## 实验步骤", "",
            "1. 核验 SPCR checkpoint、lm-eval 版本、数据集别名、BF16、batch size、显存上限和已有逐样本文件。",
            "2. 备份未完成的 pinned 汇总；评测器读取原汇总，仅运行其中缺少的任务。",
            f"3. 在 server 28 GPU {gpu} 上以 BF16、batch size 1、device_map=auto、24 GiB 显存上限执行续测。",
            "4. 验证六项任务和逐样本文件完整后更新规范汇总、报告和完成回执。", "",
            "## 实验配置", "",
            "| 项目 | 配置 |", "|---|---|",
            "| 模型 | Qwen3-32B SPCR-E13 fused checkpoint |",
            "| 测试集 | ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA OpenAI、PIQA、WinoGrande |",
            "| 评测工具 | lm-evaluation-harness 0.4.4；仓库 evaluate_six_tasks.py |",
            "| 参数 | zero-shot；BF16；batch size 1；device_map=auto；max_memory_per_gpu=24GiB |",
            f"| 设备 | server 28，GPU {gpu}；8×A100 80GB |",
            f"| checkpoint | `{CHECKPOINT}` |",
            f"| pinned 汇总 | `{OUTPUT}` |", "",
            "## 实验结果", "",
            "| 任务 | 主指标准确率 (%) | 结果来源 |", "|---|---:|---|", *rows,
            f"| **六任务等权均分** | **{100 * float(payload['macro_average_accuracy']):.4f}** | 六项合并 |", "",
            "## 结果文件", "",
            f"- pinned JSON：`{OUTPUT}`",
            f"- 逐样本目录：`{SAMPLES}`",
            f"- 本轮报告：`{report}`", "",
            "## 结果边界", "",
            "该结果对应固定 SPCR checkpoint 与 lm-eval 0.4.4；未重新运行量化、PPL 或其他种子。主表只采用六项完整后的宏平均。", "",
        ]),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    run_root = FINAL / f"six_task_resume_{args.stamp}"
    run_root.mkdir(parents=True, exist_ok=False)
    try:
        if not (CHECKPOINT / "config.json").is_file() or not PYTHON.is_file() or not EVALUATOR.is_file():
            raise FileNotFoundError("Qwen32 checkpoint or evaluator is missing")
        if not 0 <= args.gpu < 8:
            raise ValueError(f"GPU {args.gpu} is outside server-28 GPU range 0..7")
        prior = read_json(OUTPUT)
        verify_prior(prior)
        if prior.get("complete") is True and int(prior.get("completed_tasks", 0)) == len(TASKS):
            raise RuntimeError("pinned six-task result is already complete")
        prior_tasks = set(prior["task_metrics"])
        prior_gpu = str(prior.get("physical_gpu", "unknown"))
        backup = run_root / "six_tasks_partial_before_resume.json"
        shutil.copy2(OUTPUT, backup)

        gpu_rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        free = {
            int(line.split(",")[0].strip()): int(line.split(",")[1].strip())
            for line in gpu_rows.splitlines() if line.strip()
        }
        if free.get(args.gpu, 0) < 32 * 1024:
            raise RuntimeError(f"GPU {args.gpu} has less than 32 GiB free")

        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_ENABLE_PARALLEL_LOADING": "false", "HF_PARALLEL_LOADING_WORKERS": "1",
            "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1", "PERBLOCK_OS_CPU_COUNT_CAP": "1",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "PYTHONPATH": f"{RUNTIME / 'runtime_site'}:{CODE}:{CODE / 'research_propagation'}"
            + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
        })
        command = [
            str(PYTHON), "-u", str(EVALUATOR), "--model", str(CHECKPOINT),
            "--model-key", "qwen3_32b_spcr_e13_b0p35_g0p60", "--output", str(OUTPUT),
            "--samples-dir", str(SAMPLES), "--device", "cuda:0", "--device-map", "auto",
            "--max-memory-per-gpu", "24GiB", "--batch-size", "1", "--dtype", "bfloat16",
            "--trust-remote-code",
        ]
        with (run_root / "resume.log").open("w", encoding="utf-8") as stream:
            stream.write(f"stamp={args.stamp}\ngpu={args.gpu}\nprior_tasks={sorted(prior_tasks)}\n")
            stream.write(f"command={' '.join(command)}\n")
            stream.flush()
            subprocess.run(command, cwd=RUNTIME, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

        result = read_json(OUTPUT)
        if (
            result.get("complete") is not True
            or int(result.get("completed_tasks", 0)) != len(TASKS)
            or result.get("lm_eval_version") != "0.4.4"
            or set(result.get("tasks", [])) != set(TASKS)
        ):
            raise RuntimeError("resumed Qwen32 six-task result is incomplete or uses an unexpected protocol")
        for task in TASKS:
            sample_file = SAMPLES / f"{task}.jsonl"
            rows = result["task_metrics"][task].get("num_examples")
            if not sample_file.is_file() or len(sample_file.read_text(encoding="utf-8").splitlines()) != int(rows or 0):
                raise RuntimeError(f"resumed samples are incomplete for {task}")
            result["task_metrics"][task].setdefault("physical_gpu", prior_gpu if task in prior_tasks else str(args.gpu))
        result["resumed_from_tasks"] = sorted(prior_tasks)
        result["resume_gpu"] = args.gpu
        result["physical_gpus"] = sorted({str(metric.get("physical_gpu")) for metric in result["task_metrics"].values()})
        OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report = write_report(args.stamp, args.gpu, result, prior_tasks, prior_gpu)
        (run_root / "COMPLETED.txt").write_text(
            f"status=complete\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
            f"pinned_result={OUTPUT}\nresumed_from_tasks={','.join(sorted(prior_tasks))}\nreport={report}\n",
            encoding="utf-8",
        )
    except Exception as exc:
        (run_root / "FAILED.txt").write_text(
            f"status=failed\nerror={type(exc).__name__}: {exc}\nfailed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        if not (run_root / "resume.log").exists():
            (run_root / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
