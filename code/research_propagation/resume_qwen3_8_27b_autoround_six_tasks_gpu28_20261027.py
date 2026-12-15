#!/usr/bin/env python3
"""Resume only the incomplete Qwen3.8-27B AutoRound six-task accuracy stage."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
CODE = RUNTIME / "code"
RESULTS = CODE / "research_propagation/results/feishu_gaps_20261021"
ROOT = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
REQUIRED_TASKS = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_report(stamp: str, gpu: int, result: dict[str, Any], output: Path) -> Path:
    report = PROJECT / "report" / f"qwen3_8_27b_autoround_six_task_resume_{stamp}_实验报告.md"
    metrics = result["task_metrics"]
    rows = []
    labels = {
        "arc_challenge": "ARC-Challenge (acc_norm)",
        "arc_easy": "ARC-Easy (acc_norm)",
        "hellaswag": "HellaSwag (acc_norm)",
        "lambada_openai": "LAMBADA OpenAI (acc)",
        "piqa": "PIQA (acc)",
        "winogrande": "WinoGrande (acc)",
    }
    prior_tasks = set(result.get("resumed_from_tasks", []))
    for key in REQUIRED_TASKS:
        source = "复用已完成结果" if key in prior_tasks else f"本轮 GPU {gpu}"
        rows.append(f"| {labels[key]} | {100 * float(metrics[key]['primary_score']):.4f} | {source} |")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join([
            f"# Qwen3.8-27B AutoRound锚点六任务准确率续测报告（{stamp}）", "",
            "## 实验目的", "",
            "续测已有 Qwen3.8-27B AutoRound W3A16/G128 checkpoint 的六任务准确率。既有量化、WikiText-2/C4 PPL 和有效位宽文件已完整；沿用同一 pinned lm-eval 0.4.4 汇总文件中已完成的 ARC-Challenge，只计算其余五项，不重复已完成任务或量化。", "",
            "## 实验原理", "",
            "使用固定的 lm-evaluation-harness 0.4.4 zero-shot 任务定义，按六个任务各自的主指标计算等权宏平均。仅在六项任务均完成且模型、版本和样本协议匹配后覆盖主结果的规范汇总文件。", "",
            "## 实验步骤", "",
            "1. 校验 AutoRound 量化 checkpoint、WikiText-2/C4 PPL、有效位宽和上一轮部分结果。",
            "2. 备份上一轮不完整汇总，原位续写同一 JSON 与逐样本目录；评测器跳过已完成的 ARC-Challenge。",
            "3. 在分配的单张 A100 上，以 BF16、batch size 1、device_map=auto 运行剩余五项任务。",
            "4. 验证六项完整后更新规范汇总、终态回执和本报告。", "",
            "## 实验配置", "",
            "| 项目 | 配置 |", "|---|---|",
            "| 模型 | Qwen3.8-27B AutoRound 完整量化锚点 |",
            "| 量化 | W3A16/G128；200 iterations；seed42；320×4096 RedPajama source-reconstruction calibration |",
            "| 测试集 | ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA OpenAI、PIQA、WinoGrande |",
            "| 测试工具 | lm-evaluation-harness 0.4.4；仓库 evaluate_six_tasks.py |",
            "| 推理参数 | BF16；batch size 1；device_map=auto；trust_remote_code；max_memory_per_gpu=24GiB |",
            f"| 设备 | server 28 container，GPU {gpu}；8×A100 可见；本任务单卡 |",
            f"| checkpoint | `{ROOT / 'autoround_clean'}` |",
            f"| 六任务结果 | `{output}` |",
            "| 已复用的PPL/位宽 | WikiText-2 test 7.3252；C4 validation 128×2048 11.7245；packed effective bits 4.375985 |", "",
            "## 实验结果", "",
            "| 任务 | 主指标准确率 (%) | 结果来源 |", "|---|---:|---|", *rows,
            f"| **六任务等权均分** | **{100 * float(result['macro_average_accuracy']):.4f}** |", "",
            "## 结果文件", "",
            f"- 运行目录：`{ROOT}`",
            f"- 新六任务结果：`{output}`",
            f"- 本报告：`{report}`", "",
            "## 结果边界", "",
            "本次续测没有重新运行 AutoRound、PPL 或位宽审计。六项准确率来自同一个 frozen AutoRound checkpoint；主表六任务均分只有在六项任务的完整回执验证通过后才可写入。", "",
        ]),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    stamp = args.stamp
    checkpoint_file = ROOT / "checkpoint_path.txt"
    checkpoint = Path(checkpoint_file.read_text(encoding="utf-8").strip())
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint / "config.json")
    for path in (ROOT / "wikitext2_ppl_full.json", ROOT / "c4_ppl_128x2048.json", ROOT / "effective_bitwidth.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    canonical = ROOT / "six_tasks_full.json"
    prior = read_json(canonical)
    if prior.get("complete") is True and int(prior.get("completed_tasks", 0)) == 6:
        raise RuntimeError("the canonical six-task result is already complete; no rerun needed")
    if (
        prior.get("lm_eval_version") != "0.4.4"
        or prior.get("model") != str(checkpoint)
        or prior.get("model_key") != "qwen3_8_27b_autoround_w3a16g128"
        or prior.get("max_memory_per_gpu") != "24GiB"
        or prior.get("dtype") != "bfloat16"
        or prior.get("batch_size") != 1
        or prior.get("samples_dir") != str((ROOT / "six_task_samples").resolve())
    ):
        raise RuntimeError("existing partial result does not match the pinned resume protocol")
    prior_tasks = list(prior.get("task_metrics", {}))
    if not prior_tasks or any(task not in REQUIRED_TASKS for task in prior_tasks):
        raise RuntimeError(f"unexpected prior completed tasks: {prior_tasks}")

    output = canonical
    samples = ROOT / "six_task_samples"
    archive = ROOT / f"six_tasks_partial_before_resume_{stamp}.json"
    if archive.exists():
        raise FileExistsError(archive)
    shutil.copy2(output, archive)
    log = ROOT / f"six_tasks_resume_{stamp}.log"
    command = [
        str(PYTHON), "-u", str(CODE / "research_propagation/evaluate_six_tasks.py"),
        "--model", str(checkpoint), "--model-key", "qwen3_8_27b_autoround_w3a16g128",
        "--output", str(output), "--samples-dir", str(samples),
        "--device", "cuda:0", "--device-map", "auto", "--max-memory-per-gpu", "24GiB",
        "--batch-size", "1", "--dtype", "bfloat16", "--trust-remote-code",
    ]
    env = os.environ.copy()
    allowed_gpus = set(range(8))
    if args.gpu not in allowed_gpus:
        raise ValueError(f"GPU {args.gpu} is outside the eight-card server-28 allocation {sorted(allowed_gpus)}")
    gpu_rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    free_by_gpu = {
        int(row.split(",")[0].strip()): int(row.split(",")[1].strip())
        for row in gpu_rows.splitlines() if row.strip()
    }
    if free_by_gpu.get(args.gpu, 0) < 64 * 1024:
        raise RuntimeError(f"GPU {args.gpu} does not have 64 GiB free for the one-card resume")
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_ENABLE_PARALLEL_LOADING": "false", "HF_PARALLEL_LOADING_WORKERS": "1",
        "TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1", "PERBLOCK_OS_CPU_COUNT_CAP": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "PYTHONPATH": f"{RUNTIME / 'runtime_site'}:{CODE}:{CODE / 'research_propagation'}"
        + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
    })
    with log.open("w", encoding="utf-8") as stream:
        stream.write(f"stamp={stamp}\ngpu={args.gpu}\ncheckpoint={checkpoint}\ncommand={' '.join(command)}\n")
        stream.flush()
        subprocess.run(command, cwd=RUNTIME, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    result = read_json(output)
    if (
        result.get("complete") is not True
        or int(result.get("completed_tasks", 0)) != 6
        or result.get("lm_eval_version") != "0.4.4"
        or set(result.get("tasks", [])) != set(REQUIRED_TASKS)
        or not all((samples / f"{task}.jsonl").is_file() for task in REQUIRED_TASKS)
    ):
        raise RuntimeError("resumed accuracy result is incomplete or differs from the pinned protocol")

    result["resumed_from_tasks"] = prior_tasks
    result["resume_gpu"] = args.gpu
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    old_running = ROOT / "RUNNING.txt"
    if old_running.exists():
        shutil.move(str(old_running), str(ROOT / f"RUNNING_before_resume_{stamp}.txt"))
    report = write_report(stamp, args.gpu, result, output)
    (ROOT / "COMPLETED.txt").write_text(
        f"status=complete\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
        f"resume_accuracy={output}\ncanonical_six_tasks={canonical}\nresumed_from_tasks={','.join(prior_tasks)}\nreport={report}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
