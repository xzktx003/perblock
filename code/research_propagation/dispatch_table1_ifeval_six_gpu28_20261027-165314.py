#!/usr/bin/env python3
"""Run the six currently ready, blank Qwen IFEval cells on the six-card lane."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
REPORTS = PROJECT / "report"
ALLOWED_GPUS = (0, 1, 2, 3, 4, 7)
MAX_CONCURRENT_TASKS = 6
DOC_REVISION = 1194


@dataclass(frozen=True)
class Task:
    gpu: int
    model_key: str
    condition: str
    checkpoint: str
    table_cell: str


def tasks() -> list[Task]:
    return [
        Task(
            0,
            "qwen3_8b_anchor_ifeval",
            "Qwen3-8B AutoRound完整量化锚点",
            str(PROJECT / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"),
            "表1(b) / Qwen3-8B / AutoRound锚点† / IFEval",
        ),
        Task(
            1,
            "qwen3_8b_spcr_ifeval",
            "Qwen3-8B 完整SPCR模型",
            str(RESULTS / "qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model"),
            "表1(b) / Qwen3-8B / 融合SPCR（E13）† / IFEval",
        ),
        Task(
            2,
            "qwen3_14b_anchor_ifeval",
            "Qwen3-14B AutoRound完整量化锚点",
            str(PROJECT / "code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"),
            "表1(b) / Qwen3-14B / AutoRound锚点† / IFEval",
        ),
        Task(
            3,
            "qwen3_14b_spcr_ifeval",
            "Qwen3-14B 完整SPCR模型",
            str(PROJECT / "code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"),
            "表1(b) / Qwen3-14B / 融合SPCR（E14）† / IFEval",
        ),
        Task(
            4,
            "qwen3_32b_anchor_ifeval",
            "Qwen3-32B AutoRound完整量化锚点",
            str(PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"),
            "表1(b) / Qwen3-32B / AutoRound锚点 / IFEval",
        ),
        Task(
            7,
            "qwen3_32b_spcr_ifeval",
            "Qwen3-32B 完整SPCR模型",
            str(RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model"),
            "表1(b) / Qwen3-32B / 融合SPCR / IFEval",
        ),
    ]


def nvidia_rows(query: str) -> list[list[str]]:
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], text=True
    )
    return [[piece.strip() for piece in line.split(",")] for line in output.splitlines() if line.strip()]


def preflight(items: list[Task]) -> None:
    if not RUNNER.is_file():
        raise FileNotFoundError(RUNNER)
    if len(items) != MAX_CONCURRENT_TASKS or len({task.gpu for task in items}) != MAX_CONCURRENT_TASKS:
        raise RuntimeError("the first wave must contain exactly six jobs on six distinct GPUs")
    if any(task.gpu not in ALLOWED_GPUS for task in items):
        raise RuntimeError(f"task GPU assignment is outside the six-card whitelist: {ALLOWED_GPUS}")
    if len(nvidia_rows("index")) != 8:
        raise RuntimeError("expected eight A100 devices to be visible on server 28")

    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    active_pids = [line.strip() for line in active.splitlines() if line.strip().isdigit()]
    if active_pids:
        raise RuntimeError(f"refusing to overlap existing CUDA jobs; compute PIDs={active_pids}")

    gpu_memory = {int(index): int(free) for index, free in nvidia_rows("index,memory.free")}
    for task in items:
        checkpoint = Path(task.checkpoint)
        if not (checkpoint / "config.json").is_file():
            raise FileNotFoundError(checkpoint / "config.json")
        if gpu_memory.get(task.gpu, 0) < 64 * 1024:
            raise RuntimeError(f"GPU {task.gpu} has less than 64 GiB free")


def read_result(task: Task, output: Path) -> dict[str, Any]:
    result = json.loads((output / f"{task.model_key}.json").read_text(encoding="utf-8"))
    metrics = result["metrics"]
    return {
        "task": task.model_key,
        "condition": task.condition,
        "table_cell": task.table_cell,
        "gpu": task.gpu,
        "output": str(output),
        "prompt_strict_percent": 100 * float(metrics["prompt_level_strict_acc,none"]),
        "instruction_strict_percent": 100 * float(metrics["inst_level_strict_acc,none"]),
        "prompt_loose_percent": 100 * float(metrics["prompt_level_loose_acc,none"]),
        "instruction_loose_percent": 100 * float(metrics["inst_level_loose_acc,none"]),
        "num_prompts": int(result["num_prompts"]),
    }


def write_report(stamp: str, queue: Path, records: list[dict[str, Any]], failures: list[str]) -> Path:
    report = REPORTS / f"table1_ifeval_six_card_gpu28_{stamp}_实验报告.md"
    lines = [
        f"# 表1(b) Qwen系列六项 IFEval 补测报告（{stamp}）",
        "",
        "## 实验目的",
        "",
        "补齐飞书论文第5.2节表1(b)中 Qwen3-8B、Qwen3-14B、Qwen3-32B 的 AutoRound 与 SPCR IFEval 空白单元格。",
        "",
        "## 实验原理",
        "",
        "对每个模型条件使用 lm-eval-harness 的 IFEval 任务评测 541 条提示；主表指标为 prompt-level strict accuracy。每个结果必须同时通过完整提示数、样本文件、模型/条件、模板设置和时间戳报告校验。",
        "",
        "## 实验步骤",
        "",
        "1. 依据飞书文档修订版 1194 的表1(b)空白单元格冻结六个模型/条件配对。",
        "2. 检查六个量化 checkpoint、GPU 空闲状态和 64 GiB 单卡可用显存。",
        "3. 在 GPU 0、1、2、3、4、7 上各运行一个独立任务；每个任务使用 BF16、batch size 4、模型官方 chat template。",
        "4. 读取 IFEval JSON、541 条逐样本结果和报告回执；未通过完整性检查的结果不纳入主表。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        "| 模型 | Qwen3-8B、Qwen3-14B、Qwen3-32B；每种模型各测 AutoRound 锚点与 SPCR |",
        "| 数据集 | IFEval，541 prompts，zero-shot |",
        "| 主表指标 | prompt-level strict accuracy（%） |",
        "| 其他报告指标 | instruction-level strict、prompt-level loose、instruction-level loose |",
        "| 工具 | lm-evaluation-harness 0.4.4；Transformers loader |",
        "| 推理参数 | BF16；batch size 4；官方 chat template；每任务单卡，max_memory_per_gpu=64GiB |",
        "| 硬件 | server 28 container; 8×A100 visible; this wave uses GPU 0,1,2,3,4,7 only |",
        "| 并发 | 六个任务，最多占用六张卡；无种子重复 |",
        "| 文档依据 | APhqdT2jMo2m2SxaSF9cpBdXnch，revision 1194，Table 1(b) |",
        "| 结果根目录 | `" + str(RESULTS) + "` |",
        "| 调度收据 | `" + str(queue) + "` |",
        "",
        "## 实验结果",
        "",
        "| 表格单元格 | 条件 | GPU | Prompt strict (%) | Instruction strict (%) | Prompt loose (%) | Instruction loose (%) | 完整 prompts | 输出目录 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in records:
        lines.append(
            f"| {row['table_cell']} | {row['condition']} | {row['gpu']} | {row['prompt_strict_percent']:.4f} | "
            f"{row['instruction_strict_percent']:.4f} | {row['prompt_loose_percent']:.4f} | "
            f"{row['instruction_loose_percent']:.4f} | {row['num_prompts']} | `{row['output']}` |"
        )
    if failures:
        lines.extend(["", "未通过完整性校验的任务：", ""])
        lines.extend(f"- `{failure}`" for failure in failures)
    lines.extend(["", "## 结果边界", "", "本报告仅覆盖表1(b)中列明的六个 IFEval 单元格。主表只使用 prompt-level strict accuracy；其他 IFEval 指标保留在本报告和逐项 JSON 中，不计入 Qwen 六任务均分。", ""])
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    stamp = args.stamp
    items = tasks()
    preflight(items)

    queue = RESULTS / "logs" / f"table1_ifeval_six_card_gpu28_{stamp}"
    queue.mkdir(parents=True, exist_ok=False)
    outputs = {
        task.model_key: RESULTS / f"{task.model_key}_gpu{task.gpu}_dispatch_{stamp}"
        for task in items
    }
    for output in outputs.values():
        if output.exists():
            raise FileExistsError(output)

    manifest = {
        "status": "dispatching",
        "document": "APhqdT2jMo2m2SxaSF9cpBdXnch",
        "document_revision": DOC_REVISION,
        "allowed_gpus": list(ALLOWED_GPUS),
        "max_concurrent_tasks": MAX_CONCURRENT_TASKS,
        "per_task_max_memory": "64GiB",
        "stamp": stamp,
        "tasks": [
            {**asdict(task), "output": str(outputs[task.model_key]), "status": "pending"}
            for task in items
        ],
    }
    manifest_path = queue / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    procs: dict[str, subprocess.Popen[bytes]] = {}

    for task in items:
        output = outputs[task.model_key]
        log_path = queue / f"{task.model_key}.launcher.log"
        log = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            [
                "bash", str(RUNNER), str(task.gpu), task.model_key, task.condition,
                task.checkpoint, str(output), "64GiB",
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        procs[task.model_key] = proc
        manifest["tasks"][[row["model_key"] for row in manifest["tasks"]].index(task.model_key)].update(
            {"status": "running", "pid": proc.pid, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        )
        manifest["status"] = "running"
        manifest["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    (queue / "DISPATCHED.txt").write_text(
        f"status=dispatched\nstamp={stamp}\ntasks={len(items)}\n" +
        "gpus=" + ",".join(str(task.gpu) for task in items) + "\n" +
        f"started_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )

    pending = set(procs)
    failed: list[str] = []
    records: list[dict[str, Any]] = []
    while pending:
        for task in items:
            key = task.model_key
            if key not in pending:
                continue
            proc = procs[key]
            if proc.poll() is None:
                continue
            output = outputs[key]
            try:
                if proc.returncode == 0 and (output / "COMPLETED.txt").is_file():
                    records.append(read_result(task, output))
                    manifest_task = next(row for row in manifest["tasks"] if row["model_key"] == key)
                    manifest_task.update({"status": "complete", "returncode": proc.returncode})
                else:
                    failed.append(key)
                    manifest_task = next(row for row in manifest["tasks"] if row["model_key"] == key)
                    manifest_task.update({"status": "failed", "returncode": proc.returncode})
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                failed.append(key)
                manifest_task = next(row for row in manifest["tasks"] if row["model_key"] == key)
                manifest_task.update({"status": "invalid_result", "error": str(exc), "returncode": proc.returncode})
            pending.remove(key)
            manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (queue / "progress.txt").write_text(
                f"completed={len(records)}\nfailed={len(failed)}\npending={len(pending)}\n",
                encoding="utf-8",
            )
        if pending:
            time.sleep(60)

    status = "complete" if not failed and len(records) == MAX_CONCURRENT_TASKS else "partial"
    manifest["status"] = status
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest["results"] = records
    manifest["failed_tasks"] = failed
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if status == "complete":
        (queue / "COMPLETED.txt").write_text(
            f"status=complete\ncompleted_tasks={len(records)}\ncompleted_at={manifest['completed_at']}\n",
            encoding="utf-8",
        )
    else:
        (queue / "FAILED.txt").write_text(
            f"status=partial\ncompleted_tasks={len(records)}\nfailed_tasks={','.join(failed)}\ncompleted_at={manifest['completed_at']}\n",
            encoding="utf-8",
        )
    report = write_report(stamp, queue, records, failed)
    (queue / "REPORT.txt").write_text(str(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
