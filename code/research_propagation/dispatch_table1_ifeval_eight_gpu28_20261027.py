#!/usr/bin/env python3
"""Fill the remaining ready Table 1 IFEval cells using all eight GPUs on server 28."""

from __future__ import annotations

import hashlib
import json
import math
import os
import argparse
import signal
from pathlib import Path
import subprocess
import time
from dataclasses import asdict, dataclass


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
REPORTS = PROJECT / "report"
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
QWEN_GPUS = (0, 1, 2, 3)
LLAMA70_GPUS = (4, 5, 6, 7)
DOC_TOKEN = "APhqdT2jMo2m2SxaSF9cpBdXnch"
DOC_REVISION = 1198
EXPECTED_PROMPTS = 541
POLL_SECONDS = 120
MAX_CONCURRENT_EVALUATION_PROCESSES = 6
CHECKPOINT_METADATA = {
    "config.json", "generation_config.json", "quantization_config.json",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt",
}
CHECKPOINT_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".model", ".tiktoken"}


@dataclass(frozen=True)
class Task:
    model_key: str
    condition: str
    model: str
    row_model: str
    row_condition: str
    gpu_count: int = 1
    max_memory: str = "64GiB"


def task_specs() -> tuple[list[Task], Task]:
    qwen27_root = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
    qwen27_model = Path((qwen27_root / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    qwen = [
        Task(
            "qwen3_14b_anchor_ifeval", "Qwen3-14B AutoRound完整量化锚点",
            str(PROJECT / "code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"),
            "Qwen3-14B", "AutoRound锚点†",
        ),
        Task(
            "qwen3_14b_spcr_ifeval", "Qwen3-14B 完整SPCR模型",
            str(PROJECT / "code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"),
            "Qwen3-14B", "融合SPCR（E14）†",
        ),
        Task(
            "qwen3_32b_anchor_ifeval", "Qwen3-32B AutoRound完整量化锚点",
            str(PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"),
            "Qwen3-32B", "AutoRound锚点",
        ),
        Task(
            "qwen3_32b_spcr_ifeval", "Qwen3-32B 完整SPCR模型",
            str(RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model"),
            "Qwen3-32B", "融合SPCR",
        ),
        Task(
            "qwen3_8b_spcr_ifeval", "Qwen3-8B 完整SPCR模型",
            str(RESULTS / "qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model"),
            "Qwen3-8B", "融合SPCR（E13）†",
        ),
        Task(
            "qwen3_8_27b_anchor_ifeval", "Qwen3.8-27B AutoRound完整量化锚点",
            str(qwen27_model), "Qwen3.8-27B", "AutoRound锚点",
        ),
        Task(
            "llama31_8b_spcr_e15", "Llama3.1-8B-Instruct 完整SPCR模型",
            str(PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"),
            "Llama3.1-8B-Instruct", "融合SPCR（E15）†",
        ),
    ]
    llama70 = Task(
        "llama31_70b_float_source_ifeval", "Llama3.1-70B-Instruct 浮点源",
        "/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF",
        "Llama3.1-70B-Instruct", "浮点源", gpu_count=4, max_memory="36GiB",
    )
    return qwen, llama70


def nvidia_rows(query: str) -> list[list[str]]:
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], text=True
    )
    return [[part.strip() for part in line.split(",")] for line in output.splitlines() if line.strip()]


def checkpoint_fingerprint(model_path: Path) -> str:
    files = [
        path for path in model_path.rglob("*")
        if path.is_file() and (
            path.name in CHECKPOINT_METADATA or path.suffix in CHECKPOINT_WEIGHT_SUFFIXES
        )
    ]
    if not any(path.suffix in CHECKPOINT_WEIGHT_SUFFIXES for path in files):
        raise RuntimeError(f"checkpoint has no recognized weight files: {model_path}")
    manifest = [
        {
            "path": path.relative_to(model_path).as_posix(),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted(files)
    ]
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def valid_result(task: Task, output: Path, expected_fingerprint: str | None = None) -> dict | None:
    result_path = output / f"{task.model_key}.json"
    samples_path = output / f"{task.model_key}_samples.jsonl"
    if not (output / "COMPLETED.txt").is_file() or (output / "FAILED.txt").exists():
        return None
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        samples = samples_path.read_text(encoding="utf-8").splitlines()
        score = float(result["table_score_percent"])
        expected_fingerprint = expected_fingerprint or checkpoint_fingerprint(Path(task.model))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    if task.model_key.startswith("qwen3_8_27b_"):
        thinking = True
    elif task.model_key.startswith("qwen3_"):
        thinking = False
    else:
        thinking = None
    generation = result.get("generation") or {}
    if (
        result.get("complete") is not True
        or result.get("task") != "ifeval"
        or result.get("model_key") != task.model_key
        or result.get("condition") != task.condition
        or result.get("model") != str(Path(task.model).resolve())
        or result.get("lm_eval_version") != "0.4.4"
        or result.get("protocol_version") != "ifeval_explicit_chat_template_v2"
        or int(result.get("num_prompts", 0)) != EXPECTED_PROMPTS
        or result.get("table_metric") != "prompt_level_strict_acc,none"
        or generation.get("enable_thinking") is not thinking
        or generation.get("think_end_token") != ("</think>" if thinking is True else None)
        or generation.get("chat_template_control_applied") is not (thinking is not None)
        or generation.get("think_trace_filter_applied") is not (thinking is True)
        or generation.get("think_trace_policy") != (
            "remove_text_through_first_closing_think_tag" if thinking is True else None
        )
        or result.get("checkpoint_fingerprint") != expected_fingerprint
        or not math.isfinite(score)
        or not 0 <= score <= 100
        or len(samples) != EXPECTED_PROMPTS
    ):
        return None
    return result


def find_completed(task: Task) -> tuple[Path, dict] | None:
    candidates = []
    expected_fingerprint = checkpoint_fingerprint(Path(task.model))
    for result_path in RESULTS.glob(f"{task.model_key}_*/{task.model_key}.json"):
        result = valid_result(task, result_path.parent, expected_fingerprint)
        if result is not None:
            candidates.append((result_path.parent, result))
    scores = {round(float(result["table_score_percent"]), 8) for _, result in candidates}
    if len(scores) > 1:
        raise RuntimeError(f"conflicting complete IFEval results for {task.model_key}: {scores}")
    return max(candidates, key=lambda pair: pair[0].stat().st_mtime) if candidates else None


def report_text(stamp: str, status: str, records: dict[str, dict]) -> str:
    tasks, llama70 = task_specs()
    all_tasks = tasks + [llama70]
    lines = [
        f"# 表1 IFEval 八卡补测报告（{stamp}）",
        "",
        "## 实验目的",
        "",
        "补齐飞书论文第5.2节表1(b)、表1(d)中仍空缺且已有冻结 checkpoint 的 IFEval 单元格；不重复已完成的 Qwen3-8B AutoRound 锚点结果。",
        "",
        "## 实验原理",
        "",
        "使用 lm-evaluation-harness 0.4.4 的官方 IFEval 任务，对 541 条提示进行零样本生成与规则评估。主表报告 prompt-level strict accuracy；同一任务同时保存 instruction-level strict、prompt-level loose、instruction-level loose 指标及逐样本输出。",
        "",
        "## 实验步骤",
        "",
        "1. 按飞书文档修订版 1198 的表1(b)、表1(d)空白格冻结模型、条件与 checkpoint。",
        "2. 检查 8 张 GPU、模型配置文件及现有完整结果；复用任何已通过完整性审计的结果。",
        "3. Qwen 与 Llama3.1-8B IFEval 使用 GPU 0–3 动态排队；Llama3.1-70B 浮点源使用 GPU 4–7。每个任务仅运行一次，不做种子重复。",
        "4. 对结果 JSON、541 条逐样本记录、协议元数据及时间戳报告进行完整性校验。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        "| 模型与条件 | Qwen3-8B SPCR、Qwen3-14B AutoRound/SPCR、Qwen3-32B AutoRound/SPCR、Qwen3.8-27B AutoRound、Llama3.1-8B SPCR、Llama3.1-70B 浮点源 |",
        "| 数据集 | lm-eval IFEval，541 prompts，zero-shot |",
        "| 主表指标 | prompt-level strict accuracy (%) |",
        "| 辅助指标 | instruction-level strict、prompt-level loose、instruction-level loose |",
        "| 工具 | lm-evaluation-harness 0.4.4；仓库 `evaluate_ifeval_lm_eval_cached_20261023.py` |",
        "| 生成精度 | BF16；模型官方 chat template；使用 IFEval 任务默认生成配置 |",
        "| 批大小 | Qwen3 8/14/32/27B=4；Llama3.1-8B=4；Llama3.1-70B=2 |",
        "| 显存上限 | 单卡任务64GiB；Llama3.1-70B每卡36GiB |",
        "| 硬件与并行 | server 28，8×A100 80GB；GPU 0–3 承担单卡任务，GPU 4–7 承担70B多卡任务；全程最多6个评测进程 |",
        "| 文档依据 | `" + DOC_TOKEN + "`，revision 1198，Table 1(b)/(d) |",
        "| 队列结果 | `" + str(RESULTS / "logs" / f"table1_ifeval_eight_gpu28_{stamp}") + "` |",
        "",
        "## 实验结果",
        "",
        "| 主表单元格 | 条件 | GPU | Prompt strict (%) | Instruction strict (%) | Prompt loose (%) | Instruction loose (%) | 完成状态 | 结果目录 |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for task in all_tasks:
        record = records.get(task.model_key, {})
        result = record.get("result", {})
        metrics = result.get("metrics", {})
        vals = []
        for name in (
            "prompt_level_strict_acc,none",
            "inst_level_strict_acc,none",
            "prompt_level_loose_acc,none",
            "inst_level_loose_acc,none",
        ):
            try:
                vals.append(f"{100 * float(metrics[name]):.4f}")
            except (KeyError, TypeError, ValueError):
                vals.append("待完成")
        gpu_text = ",".join(str(g) for g in record.get("gpus", [])) or "排队中"
        output = record.get("output", "待分配")
        state = record.get("status", status)
        lines.append(
            f"| 表格行 {task.row_model} / {task.row_condition} | {task.condition} | {gpu_text} | "
            f"{' | '.join(vals)} | {state} | `{output}` |"
        )
    lines.extend([
        "",
        "## 结果边界",
        "",
        "仅完整通过协议校验的 541-prompt 结果可回填飞书单元格。未完成、失败或仅有部分日志的任务保持空白；结果不用于调参或选择 checkpoint。",
        "",
    ])
    return "\n".join(lines)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=os.environ.get("PERBLOCK_IFEVAL_STAMP", time.strftime("%Y%m%d-%H%M%S")))
    args = parser.parse_args()
    stamp = args.stamp
    queue = RESULTS / "logs" / f"table1_ifeval_eight_gpu28_{stamp}"
    queue.mkdir(parents=True, exist_ok=False)
    report = REPORTS / f"table1_ifeval_eight_gpu28_{stamp}_实验报告.md"
    qwen_tasks, llama70_task = task_specs()
    tasks = qwen_tasks + [llama70_task]

    if not RUNNER.is_file():
        raise FileNotFoundError(RUNNER)
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    gpu_rows = nvidia_rows("index,memory.free")
    if len(gpu_rows) != 8 or [int(row[0]) for row in gpu_rows] != list(range(8)):
        raise RuntimeError(f"expected physical GPUs 0..7; found {gpu_rows}")
    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    active = [line.strip() for line in busy.splitlines() if line.strip().isdigit()]
    if active:
        raise RuntimeError(f"refusing to overlap existing CUDA jobs: {active}")
    for task in tasks:
        model = Path(task.model)
        if not (model / "config.json").is_file():
            raise FileNotFoundError(model / "config.json")
        if len(gpu_rows) < task.gpu_count:
            raise RuntimeError(f"insufficient GPUs for {task.model_key}")

    records: dict[str, dict] = {}
    pending: list[tuple[Task, int]] = []
    for task in tasks:
        existing = find_completed(task)
        if existing:
            output, result = existing
            records[task.model_key] = {
                "status": "reused_completed",
                "gpus": [],
                "output": str(output),
                "result": result,
            }
        else:
            pending.append((task, 0))

    manifest = {
        "status": "running",
        "document": DOC_TOKEN,
        "document_revision": DOC_REVISION,
        "table_cells": "5.2 Table 1(b) and 1(d)",
        "allowed_gpus": list(range(8)),
        "qwen_pool_gpus": list(QWEN_GPUS),
        "llama70_gpus": list(LLAMA70_GPUS),
        "max_concurrent_evaluation_processes": MAX_CONCURRENT_EVALUATION_PROCESSES,
        "stamp": stamp,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tasks": [
            {**asdict(task), "gpu": None, "gpus": [], "status": records.get(task.model_key, {}).get("status", "pending")}
            for task in tasks
        ],
    }
    manifest_path = queue / "manifest.json"
    write_json(manifest_path, manifest)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(report_text(stamp, "running", records), encoding="utf-8")

    llama70_pending = any(task.model_key == llama70_task.model_key and attempt == 0 for task, attempt in pending)
    free_gpus = list(QWEN_GPUS) + ([] if llama70_pending else list(LLAMA70_GPUS))
    running: dict[str, dict] = {}
    retries: list[tuple[Task, int]] = []
    llama_job: dict | None = None
    shutdown_signal: dict[str, int | None] = {"number": None}

    def request_shutdown(signum: int, _frame: object) -> None:
        shutdown_signal["number"] = signum

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    def update_task(task: Task, status: str, **fields: object) -> None:
        row = next(item for item in manifest["tasks"] if item["model_key"] == task.model_key)
        row.update({"status": status, **fields})
        write_json(manifest_path, manifest)
        report.write_text(report_text(stamp, status, records), encoding="utf-8")

    def cancel_active_jobs() -> None:
        jobs = list(running.values()) + ([llama_job] if llama_job is not None else [])
        for job in jobs:
            proc = job["proc"]
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass

        for job in jobs:
            proc = job["proc"]
            if proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()

            task = job["task"]
            result = valid_result(task, job["output"])
            if result is not None:
                records[task.model_key] = {
                    **records.get(task.model_key, {}),
                    "status": "complete",
                    "result": result,
                }
                update_task(
                    task,
                    "complete",
                    gpus=job["gpus"],
                    output=str(job["output"]),
                    returncode=proc.returncode,
                )
            else:
                records[task.model_key] = {
                    **records.get(task.model_key, {}),
                    "status": "cancelled",
                    "output": str(job["output"]),
                    "gpus": job["gpus"],
                }
                update_task(
                    task,
                    "cancelled",
                    gpus=job["gpus"],
                    output=str(job["output"]),
                    returncode=proc.returncode,
                    valid_result=False,
                )

        ended_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        manifest.update(
            {
                "status": "cancelled",
                "cancelled_at": ended_at,
                "cancel_signal": shutdown_signal["number"],
                "reason": "received SIGTERM or SIGINT",
            }
        )
        write_json(manifest_path, manifest)
        report.write_text(report_text(stamp, "cancelled", records), encoding="utf-8")
        (queue / "CANCELLED.txt").write_text(
            f"status=cancelled\ncancelled_at={ended_at}\nsignal={shutdown_signal['number']}\n",
            encoding="utf-8",
        )
        (queue / "REPORT.txt").write_text(f"{report}\n", encoding="utf-8")

    def launch(task: Task, gpus: list[int], attempt: int) -> dict:
        gpu_list = ",".join(str(gpu) for gpu in gpus)
        if task.model_key == "llama31_8b_spcr_e15":
            dirname = f"llama31_8b_ifeval_parallel_{stamp}" + (f"_retry{attempt}" if attempt else "")
        else:
            gpu_tag = "-".join(str(gpu) for gpu in gpus)
            dirname = f"{task.model_key}_gpu{gpu_tag}_dispatch_{stamp}" + (f"_retry{attempt}" if attempt else "")
        output = RESULTS / dirname
        output.mkdir(parents=True, exist_ok=False)
        log_path = queue / f"{task.model_key}{'_retry' + str(attempt) if attempt else ''}.launcher.log"
        with log_path.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(
                ["bash", str(RUNNER), gpu_list, task.model_key, task.condition, task.model, str(output), task.max_memory],
                cwd=PROJECT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        record = {"status": "running", "gpus": gpus, "output": str(output), "log": str(log_path), "attempt": attempt}
        records[task.model_key] = record
        update_task(task, "running", gpu=gpus[0], gpus=gpus, output=str(output), pid=proc.pid, attempt=attempt)
        return {"task": task, "gpus": gpus, "output": output, "proc": proc, "attempt": attempt}

    # Reserve GPUs 4..7 for one four-card 70B task; Qwen tasks occupy all four remaining cards.
    if any(task.model_key == llama70_task.model_key for task, _ in pending):
        min_free = 38 * 1024
        per_gpu_free = {int(row[0]): int(row[1]) for row in gpu_rows}
        if any(per_gpu_free.get(gpu, 0) < min_free for gpu in LLAMA70_GPUS):
            raise RuntimeError(f"insufficient free memory for Llama3.1-70B on GPUs {LLAMA70_GPUS}")
        llama_job = launch(llama70_task, list(LLAMA70_GPUS), 0)
        pending = [(task, attempt) for task, attempt in pending if task.model_key != llama70_task.model_key]
        llama_job["task"] = llama70_task
        llama_job["is_llama70"] = True
    (queue / "DISPATCHED.txt").write_text(
        f"status=dispatched\nstamp={stamp}\nqwen_tasks={len(qwen_tasks)}\n"
        f"llama70_task={llama70_task.model_key}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )

    while pending or running or llama_job:
        if shutdown_signal["number"] is not None:
            cancel_active_jobs()
            return

        # Start Qwen/Llama8 tasks as soon as a physical single-GPU slot is free.
        started = False
        remaining: list[tuple[Task, int]] = []
        active_count = len(running) + int(llama_job is not None)
        for task, attempt in pending:
            if (
                active_count >= MAX_CONCURRENT_EVALUATION_PROCESSES
                or len(free_gpus) < task.gpu_count
            ):
                remaining.append((task, attempt))
                continue
            gpus = sorted(free_gpus[: task.gpu_count])
            free_gpus = [gpu for gpu in free_gpus if gpu not in gpus]
            job = launch(task, gpus, attempt)
            running[task.model_key] = job
            active_count += 1
            started = True
        pending = remaining

        for key, job in list(running.items()):
            proc = job["proc"]
            if proc.poll() is None:
                continue
            task = job["task"]
            result = valid_result(task, job["output"])
            free_gpus.extend(job["gpus"])
            del running[key]
            if result is not None:
                records[key] = {**records.get(key, {}), "status": "complete", "result": result}
                update_task(task, "complete", gpus=job["gpus"], output=str(job["output"]), returncode=proc.returncode)
            elif job["attempt"] < 1:
                pending.append((task, job["attempt"] + 1))
                update_task(task, "retry_pending", failed_output=str(job["output"]), returncode=proc.returncode)
            else:
                records[key] = {**records.get(key, {}), "status": "failed", "output": str(job["output"]), "gpus": job["gpus"]}
                update_task(task, "failed", output=str(job["output"]), returncode=proc.returncode)

        if llama_job and llama_job["proc"].poll() is not None:
            job = llama_job
            task = job["task"]
            result = valid_result(task, job["output"])
            if result is not None:
                records[task.model_key] = {**records.get(task.model_key, {}), "status": "complete", "result": result}
                update_task(task, "complete", gpus=job["gpus"], output=str(job["output"]), returncode=job["proc"].returncode)
                free_gpus.extend(job["gpus"])
            elif job["attempt"] < 1:
                retries.append((task, job["attempt"] + 1))
                update_task(task, "retry_pending", failed_output=str(job["output"]), returncode=job["proc"].returncode)
            else:
                records[task.model_key] = {**records.get(task.model_key, {}), "status": "failed", "output": str(job["output"]), "gpus": job["gpus"]}
                update_task(task, "failed", output=str(job["output"]), returncode=job["proc"].returncode)
                free_gpus.extend(job["gpus"])
            llama_job = None

        if retries and llama_job is None:
            task, attempt = retries.pop(0)
            llama_job = launch(task, list(LLAMA70_GPUS), attempt)
            llama_job["task"] = task
            llama_job["is_llama70"] = True
            started = True

        if not started and (pending or running or llama_job):
            time.sleep(POLL_SECONDS)

    statuses = [records.get(task.model_key, {}).get("status", "failed") for task in tasks]
    manifest["status"] = "complete" if all(state in {"complete", "reused_completed"} for state in statuses) else "partial"
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_json(manifest_path, manifest)
    report.write_text(report_text(stamp, manifest["status"], records), encoding="utf-8")
    marker = "COMPLETED.txt" if manifest["status"] == "complete" else "PARTIAL.txt"
    (queue / marker).write_text(f"status={manifest['status']}\ncompleted_at={manifest['completed_at']}\n", encoding="utf-8")
    (queue / "REPORT.txt").write_text(f"{report}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
