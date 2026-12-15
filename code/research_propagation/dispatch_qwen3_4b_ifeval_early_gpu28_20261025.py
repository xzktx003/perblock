#!/usr/bin/env python3
"""Dispatch ready Qwen3-4B IFEval rows into newly available GPU slots."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT = RESULTS / "logs/qwen3_4b_ifeval_early_gpu28_20261025"
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
MAX_PROGRAMS = 6
MIN_FREE_MIB = 45056


@dataclass(frozen=True)
class Task:
    model_key: str
    condition: str
    checkpoint: Path


TASKS = [
    Task(
        "qwen3_4b_source_ifeval",
        "Qwen3-4B 浮点源模型",
        Path("/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"),
    ),
    Task(
        "qwen3_4b_anchor_ifeval",
        "Qwen3-4B AutoRound 完整量化锚点",
        RUNTIME / "code/research_propagation/results/unified_table_fill_20261021/anchors/qwen3_4b_w3a16g128_20261021-140823/checkpoint",
    ),
    Task(
        "qwen3_4b_spcr_ifeval",
        "Qwen3-4B 完整 SPCR 模型",
        RUNTIME / "code/research_propagation/results/unified_table_fill_20261021/quality/qwen3_4b_n16_nu1_g16_lambda0p25_qdq0p025_final_quality_20261021-1824/quality/final/model",
    ),
]


def note(message: str) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with (LOG_ROOT / "scheduler.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
    return values


def active_roots() -> int:
    output = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for line in output.splitlines():
        pieces = line.strip().split(maxsplit=1)
        if len(pieces) != 2 or pieces[0].startswith("Z"):
            continue
        try:
            args = shlex.split(pieces[1])
        except ValueError:
            continue
        if len(args) >= 2 and args[0] == "bash" and "/code/research_propagation/run_" in args[1] and args[1].endswith(".sh"):
            count += 1
    return count


def pid_alive(pid: int) -> bool:
    try:
        state = subprocess.check_output(["ps", "-p", str(pid), "-o", "stat="], text=True).strip()
    except subprocess.CalledProcessError:
        return False
    return bool(state) and not state.startswith("Z")


def complete_result(output: Path, task: Task) -> bool:
    if not (output / "COMPLETED.txt").is_file():
        return False
    try:
        data = json.loads((output / f"{task.model_key}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("complete") is True


def find_prior_complete(task: Task) -> Path | None:
    candidates = sorted(RESULTS.glob(f"{task.model_key}_*"), key=lambda path: path.stat().st_mtime, reverse=True)
    return next((path for path in candidates if complete_result(path, task)), None)


def gpu_candidates(reserved: set[int]) -> list[tuple[float, int, int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    instantaneous: dict[int, int] = {}
    free_memory: dict[int, int] = {}
    for row in rows.splitlines():
        index, free_mib, utilization = (part.strip() for part in row.split(","))
        if index.isdigit() and free_mib.isdigit() and utilization.isdigit():
            instantaneous[int(index)] = int(utilization)
            free_memory[int(index)] = int(free_mib)

    samples: dict[int, list[int]] = {}
    try:
        dmon = subprocess.check_output(["nvidia-smi", "dmon", "-s", "u", "-c", "8"], text=True)
        for row in dmon.splitlines():
            parts = row.split()
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                samples.setdefault(int(parts[0]), []).append(int(parts[1]))
    except subprocess.CalledProcessError:
        pass

    candidates = []
    for gpu, free in free_memory.items():
        utilization_samples = samples.get(gpu, [])
        util = sum(utilization_samples) / len(utilization_samples) if utilization_samples else instantaneous[gpu]
        if gpu not in reserved and free >= MIN_FREE_MIB:
            candidates.append((util, -free, gpu))
    return sorted(candidates)


def main() -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if (LOG_ROOT / "COMPLETED.txt").is_file():
        return
    active: dict[str, dict[str, object]] = {}
    completed: dict[str, str] = {}
    failed: dict[str, str] = {}
    pending: list[Task] = []

    for task in TASKS:
        task_root = LOG_ROOT / task.model_key
        task_root.mkdir(parents=True, exist_ok=True)
        prior = find_prior_complete(task)
        if prior is not None:
            completed[task.model_key] = str(prior)
            note(f"reusing completed IFEval row {task.model_key}: {prior}")
            continue

        receipt = read_kv(task_root / "DISPATCHED.txt")
        try:
            pid = int(receipt.get("pid", "0"))
            output = Path(receipt["output"])
            gpu = int(receipt.get("gpu", "-1"))
        except (KeyError, ValueError):
            pid, gpu = 0, -1
            output = Path()
        if pid and output.is_dir() and pid_alive(pid) and not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
            active[task.model_key] = {"task": task, "pid": pid, "gpu": gpu, "output": output, "proc": None}
            note(f"adopted running IFEval row {task.model_key} pid={pid} gpu={gpu} output={output}")
        else:
            pending.append(task)

    while pending or active:
        for model_key, entry in list(active.items()):
            task = entry["task"]
            output = entry["output"]
            pid = int(entry["pid"])
            proc = entry["proc"]
            if (output / "COMPLETED.txt").is_file():
                if complete_result(output, task):
                    completed[model_key] = str(output)
                    note(f"IFEval row complete: {model_key} output={output}")
                else:
                    failed[model_key] = str(output)
                    note(f"IFEval row has an invalid completion receipt: {model_key} output={output}")
                del active[model_key]
            elif (output / "FAILED.txt").is_file():
                failed[model_key] = str(output)
                note(f"IFEval row failed: {model_key} output={output}")
                del active[model_key]
            elif not pid_alive(pid) and (proc is None or proc.poll() is not None):
                (output / "FAILED.txt").write_text(
                    f"status=failed\nreason=runner_exited_without_terminal_receipt\n"
                    f"pid={pid}\nfailed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                failed[model_key] = str(output)
                note(f"IFEval row exited without terminal receipt: {model_key} pid={pid}")
                del active[model_key]

        reserved = {int(entry["gpu"]) for entry in active.values() if int(entry["gpu"]) >= 0}
        while pending and active_roots() < MAX_PROGRAMS:
            candidates = gpu_candidates(reserved)
            if not candidates:
                break
            util, negative_free, gpu = candidates[0]
            task = pending.pop(0)
            if not (task.checkpoint / "config.json").is_file():
                failed[task.model_key] = f"checkpoint_missing:{task.checkpoint}"
                note(f"checkpoint missing for {task.model_key}: {task.checkpoint}")
                continue

            task_root = LOG_ROOT / task.model_key
            stamp = time.strftime("%Y%m%d-%H%M%S")
            output = RESULTS / f"{task.model_key}_early_gpu28_{stamp}"
            output.mkdir(parents=True, exist_ok=False)
            log_path = task_root / f"launcher_{stamp}.log"
            command = [
                "bash", str(RUNNER), str(gpu), task.model_key, task.condition,
                str(task.checkpoint), str(output), "64GiB",
            ]
            with log_path.open("w", encoding="utf-8") as stream:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            (task_root / "DISPATCHED.txt").write_text(
                f"pid={proc.pid}\ngpu={gpu}\ncheckpoint={task.checkpoint}\noutput={output}\n"
                f"started_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                encoding="utf-8",
            )
            active[task.model_key] = {"task": task, "pid": proc.pid, "gpu": gpu, "output": output, "proc": proc}
            reserved.add(gpu)
            note(f"dispatched {task.model_key} pid={proc.pid} gpu={gpu} util_before={util} free_mib_before={-negative_free} output={output}")

        manifest = [
            {"model_key": task.model_key, "condition": task.condition, "checkpoint": str(task.checkpoint),
             "status": "completed" if task.model_key in completed else "failed" if task.model_key in failed else "running" if task.model_key in active else "pending",
             "output": completed.get(task.model_key) or failed.get(task.model_key) or str(active.get(task.model_key, {}).get("output", "")),
             "gpu": active.get(task.model_key, {}).get("gpu")}
            for task in TASKS
        ]
        (LOG_ROOT / "task_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if pending or active:
            time.sleep(30)

    status = "complete" if len(completed) == len(TASKS) and not failed else "partial"
    (LOG_ROOT / "COMPLETED.txt").write_text(
        f"status={status}\nexpected={len(TASKS)}\ncompleted={len(completed)}\nfailed={len(failed)}\n"
        f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    note(f"early Qwen3-4B IFEval queue terminal: {status}, completed={completed}, failed={failed}")


if __name__ == "__main__":
    main()
