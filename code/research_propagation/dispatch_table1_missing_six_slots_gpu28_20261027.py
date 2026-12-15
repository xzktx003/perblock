#!/usr/bin/env python3
"""Keep missing Table 1 and ready Table 3 evaluation chains within the six-card cap."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
REPORTS = PROJECT / "report"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
WORKER = PROJECT / "code/research_propagation/run_table1_missing_chain_20261027.py"
MAX_ACTIVE_GPU_CARDS = 6
MAX_CONCURRENT_EXPERIMENT_CHAINS = 6
GPU_PREFERENCE = (0, 1, 2, 3, 4, 5, 6, 7)
POLL_SECONDS = 30
MAX_RETRIES = 1


@dataclass(frozen=True)
class Job:
    task_key: str
    gpu_count: int
    summary: str


JOBS = (
    Job("qwen3_8_27b_spcr_pipeline", 4, "Qwen3.8-27B SPCR 完整量化链（4卡）"),
    Job("qwen3_8_27b_anchor_accuracy", 1, "Qwen3.8-27B AutoRound 六任务准确率"),
    Job("qwen3_8_27b_anchor_ifeval", 1, "Qwen3.8-27B AutoRound IFEval"),
    Job("qwen3_32b_spcr_six_task_accuracy", 1, "Qwen3-32B SPCR 六任务准确率续测"),
    Job("qwen3_32b_spcr_ifeval", 1, "Qwen3-32B SPCR IFEval"),
    Job("qwen3_32b_anchor_ifeval", 1, "Qwen3-32B AutoRound IFEval"),
    Job("qwen3_32b_deployment_pair", 1, "Qwen3-32B AutoRound/SPCR 成对部署"),
)


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def gpu_snapshot() -> tuple[list[dict[str, int]], list[str]]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in output.splitlines():
        index, free, total, utilization = [part.strip() for part in line.split(",")]
        rows.append({"index": int(index), "free_mib": int(free), "total_mib": int(total), "utilization_percent": int(utilization)})
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    pids = [line.strip() for line in apps.splitlines() if line.strip().isdigit()]
    return rows, pids


def pids_current() -> int | None:
    try:
        return int(Path("/sys/fs/cgroup/pids.current").read_text().strip())
    except (OSError, ValueError):
        return None


def report_text(stamp: str, manifest: dict) -> str:
    lines = [
        f"# 表1与表3缺失实验六卡并行补测报告（{stamp}）", "",
        "## 实验目的", "",
        "按飞书文档 revision 1220 的表1空白单元格补测已具备冻结 checkpoint 的主表结果；同一链任务依次完成所需的六/八任务准确率和 IFEval，避免把不完整或不同评测协议的结果拼接进表格。", "",
        "## 实验原理", "",
        "使用 pinned lm-evaluation-harness 0.4.4 和官方 zero-shot 任务定义。六任务/八任务宏平均由任务主指标等权计算；IFEval 主表值采用 541 条提示的 prompt-level strict accuracy。所有结果需通过模型身份、协议版本、样本数和逐任务指标校验。", "",
        "## 实验步骤", "",
        "1. 对照飞书 revision 1220 的表1与表3空白格，复用已完整回执，只调度尚缺的指标。",
        "2. 预检 28 服务器的空闲卡和 frozen checkpoint；过滤高利用率或显存不足的卡。",
        "3. 最多同时占用六张物理GPU；Qwen3.8-27B SPCR链占4卡，其余单卡评测按空闲卡依次补位，单卡实验链并发上限为6。",
        "4. 所有进程限制 CPU 线程数为 1；只在指定的六张卡上调度，避免超过用户给定并发上限。",
        "5. 只有完整 JSON、样本回执和时间戳报告通过验证后，才允许回填飞书空格。", "",
        "## 实验配置", "", "| 项目 | 配置 |", "|---|---|",
        "| 评测任务 | Qwen3.8-27B SPCR与AutoRound；Qwen3-32B SPCR/AutoRound；Qwen3-32B成对部署 |",
        "| 数据集 | ARC-C、ARC-E、HellaSwag、LAMBADA OpenAI、PIQA、WinoGrande；Llama 行另含 BoolQ/MMLU；IFEval 541 prompts |",
        "| 评测工具 | lm-evaluation-harness 0.4.4；仓库 evaluate_six_tasks.py、evaluate_llama8_tasks.py、IFEval 缓存评测器 |",
        "| 推理精度 | BF16；zero-shot；任务默认生成配置 |",
        f"| 设备 | server 28 容器可见 8×80GiB GPU；本队列使用 GPU {', '.join(map(str, manifest.get('gpu_pool', [])))}，最多 6 张卡同时运行 |",
        "| 并行约束 | OMP/MKL/OpenBLAS/NumExpr/Rayon/PERBLOCK worker 均限为 1；调度间隔 30 秒 |",
        f"| 文档依据 | `APhqdT2jMo2m2SxaSF9cpBdXnch`，revision 1220，表1(a)–(d)与表3 |",
        f"| 队列清单 | `{manifest['manifest_path']}` |", "",
        "## 实验结果", "", "| 任务 | GPU | 状态 | 结果/日志 |", "|---|---|---|---|",
    ]
    for task in manifest["tasks"]:
        gpus = ",".join(map(str, task.get("gpus", []))) or "排队中"
        output = task.get("status_path") or task.get("worker_log") or "待分配"
        lines.append(f"| {task['summary']} | {gpus} | {task['status']} | `{output}` |")
    lines.extend([
        "", "## 结果边界", "",
        "被取消、协议不匹配、未通过完整性检查或没有对应 checkpoint 的单元格继续留空；没有进行 seed 重复。详细逐任务报告与机器可读结果保存在 `code/` 和本报告目录。", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    stamp = args.stamp
    queue = RESULTS / "logs" / f"table1_missing_six_cards_gpu28_{stamp}"
    queue.mkdir(parents=True, exist_ok=False)
    manifest_path = queue / "manifest.json"
    report_path = REPORTS / f"table1_missing_six_cards_gpu28_{stamp}_实验报告.md"
    if not PYTHON.is_file() or not WORKER.is_file():
        raise FileNotFoundError("server-28 Python or table backfill worker is missing")

    gpu_rows, compute_pids = gpu_snapshot()
    if len(gpu_rows) != 8 or [row["index"] for row in gpu_rows] != list(range(8)):
        raise RuntimeError(f"expected physical GPUs 0..7; got {gpu_rows}")
    if compute_pids:
        raise RuntimeError(f"refusing to overlap visible GPU computations: {compute_pids}")
    rows_by_index = {row["index"]: row for row in gpu_rows}
    selected_rows = []
    for gpu in GPU_PREFERENCE:
        row = rows_by_index[gpu]
        if row["free_mib"] >= 48_000 and row["utilization_percent"] < 10:
            selected_rows.append(row)
        if len(selected_rows) == MAX_ACTIVE_GPU_CARDS:
            break
    if len(selected_rows) != MAX_ACTIVE_GPU_CARDS:
        raise RuntimeError(f"fewer than six idle GPUs have 48 GiB free: {selected_rows}")
    gpu_pool = tuple(row["index"] for row in selected_rows)

    manifest = {
        "status": "running", "stamp": stamp, "document": "APhqdT2jMo2m2SxaSF9cpBdXnch",
        "document_revision": 1220, "queue_path": str(queue), "manifest_path": str(manifest_path),
        "report_path": str(report_path), "started_at": now(),
        "max_concurrent_experiment_chains": MAX_CONCURRENT_EXPERIMENT_CHAINS,
        "max_simultaneous_gpu_cards": MAX_ACTIVE_GPU_CARDS, "gpu_pool": list(gpu_pool),
        "visible_gpus": gpu_rows, "initial_compute_pids": compute_pids, "initial_pids_current": pids_current(),
        "tasks": [{**asdict(job), "status": "pending", "gpus": [], "attempt": 0} for job in JOBS],
    }
    write_json(manifest_path, manifest)
    report_path.write_text(report_text(stamp, manifest), encoding="utf-8")

    free_gpus = list(gpu_pool)
    pending = [(job, 0) for job in JOBS]
    running: dict[str, dict] = {}
    shutdown: dict[str, int | None] = {"signal": None}

    def request_shutdown(signum: int, _frame: object) -> None:
        shutdown["signal"] = signum

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGINT, request_shutdown)

    def update_task(task_key: str, state: str, **fields: object) -> None:
        item = next(row for row in manifest["tasks"] if row["task_key"] == task_key)
        item.update({"status": state, **fields})
        manifest["pids_current"] = pids_current()
        manifest["updated_at"] = now()
        write_json(manifest_path, manifest)
        report_path.write_text(report_text(stamp, manifest), encoding="utf-8")

    def launch(job: Job, gpus: list[int], attempt: int) -> dict:
        task_dir = queue / job.task_key / f"attempt_{attempt}"
        task_dir.mkdir(parents=True, exist_ok=True)
        status_path = task_dir / "task_status.json"
        worker_log = task_dir / "worker.log"
        command = [
            str(PYTHON), "-u", str(WORKER), "--task-key", job.task_key,
            "--gpu-list", ",".join(map(str, gpus)), "--queue-dir", str(queue),
            "--stamp", stamp, "--attempt", str(attempt),
        ]
        with worker_log.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(
                command, cwd=PROJECT, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "PERBLOCK_OS_CPU_COUNT_CAP": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )
        update_task(
            job.task_key, "running", gpus=gpus, attempt=attempt, pid=proc.pid,
            status_path=str(status_path), worker_log=str(worker_log), started_at=now(),
        )
        return {"job": job, "gpus": gpus, "attempt": attempt, "proc": proc,
                "status_path": status_path, "worker_log": worker_log}

    def cancel_running() -> None:
        for job in running.values():
            proc = job["proc"]
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for key, job in list(running.items()):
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
            status_path = job["status_path"]
            if status_path.is_file():
                try:
                    worker_status = json.loads(status_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    worker_status = {}
                worker_status.update({
                    "status": "cancelled",
                    "cancelled_at": now(),
                    "cancelled_by_dispatcher": True,
                    "returncode": proc.returncode,
                })
                write_json(status_path, worker_status)
            update_task(key, "cancelled", gpus=job["gpus"], attempt=job["attempt"], returncode=proc.returncode)
        manifest.update({"status": "cancelled", "cancelled_at": now(), "cancel_signal": shutdown["signal"]})
        write_json(manifest_path, manifest)
        report_path.write_text(report_text(stamp, manifest), encoding="utf-8")
        (queue / "CANCELLED.txt").write_text(f"status=cancelled\ncancelled_at={now()}\n", encoding="utf-8")

    while pending or running:
        if shutdown["signal"] is not None:
            cancel_running()
            return

        started = False
        remaining = []
        for job, attempt in pending:
            if len(running) >= MAX_CONCURRENT_EXPERIMENT_CHAINS or len(free_gpus) < job.gpu_count:
                remaining.append((job, attempt))
                continue
            gpus = sorted(free_gpus[:job.gpu_count])
            free_gpus = [gpu for gpu in free_gpus if gpu not in gpus]
            running[job.task_key] = launch(job, gpus, attempt)
            started = True
        pending = remaining

        for key, job in list(running.items()):
            proc = job["proc"]
            if proc.poll() is None:
                continue
            try:
                status = json.loads(job["status_path"].read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                status = {}
            free_gpus.extend(job["gpus"])
            del running[key]
            if proc.returncode == 0 and status.get("status") == "complete":
                update_task(key, "complete", gpus=job["gpus"], attempt=job["attempt"],
                            status_path=str(job["status_path"]), worker_log=str(job["worker_log"]),
                            result_refs={k: status[k] for k in ("accuracy_result", "ifeval_result", "deployment_output", "spcr_output") if k in status},
                            completed_at=now())
            elif job["attempt"] < MAX_RETRIES:
                pending.append((job["job"], job["attempt"] + 1))
                update_task(key, "retry_pending", gpus=job["gpus"], attempt=job["attempt"],
                            returncode=proc.returncode, failed_status=status.get("error"),
                            worker_log=str(job["worker_log"]))
            else:
                update_task(key, "failed", gpus=job["gpus"], attempt=job["attempt"],
                            returncode=proc.returncode, failed_status=status.get("error"),
                            worker_log=str(job["worker_log"]), failed_at=now())

        if not started and (pending or running):
            time.sleep(POLL_SECONDS)

    states = [task["status"] for task in manifest["tasks"]]
    manifest.update({"status": "complete" if all(state == "complete" for state in states) else "partial", "completed_at": now()})
    manifest["pids_current"] = pids_current()
    write_json(manifest_path, manifest)
    report_path.write_text(report_text(stamp, manifest), encoding="utf-8")
    marker = "COMPLETED.txt" if manifest["status"] == "complete" else "PARTIAL.txt"
    (queue / marker).write_text(f"status={manifest['status']}\ncompleted_at={manifest['completed_at']}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
