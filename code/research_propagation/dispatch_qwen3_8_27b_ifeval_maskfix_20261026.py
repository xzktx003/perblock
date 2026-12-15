#!/usr/bin/env python3
"""Fill Qwen3.8-27B Table-1 IFEval cells after the mask-fix anchor recovery."""

from __future__ import annotations

import fcntl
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
LOGS = RESULTS / "logs"
QUEUE = Path(os.environ.get("QWEN27_IFEVAL_QUEUE", str(LOGS / "qwen3_8_27b_ifeval_maskfix_20261026")))
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
PYTHON = "/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python"
ANCHOR_QUEUE = Path(os.environ.get("QWEN27_ANCHOR_QUEUE", str(LOGS / "qwen3_8_27b_autoround_maskfix_retry_20261026")))
SPCR_QUEUE = Path(os.environ.get("QWEN27_SPCR_QUEUE", str(LOGS / "qwen3_8_27b_spcr_e13_maskfix_20261026")))
SOURCE = Path("/data01/home/zukang.xu/.cache/models/Qwen3.8-27B")
ALLOWED_GPU_IDS = {0, 1, 2, 3, 4, 7}
MAX_ACTIVE_GPU_PROGRAMS = 6


@dataclass(frozen=True)
class Task:
    key: str
    condition: str
    checkpoint: Path


TASKS = [Task("qwen3_8_27b_source_ifeval", "Qwen3.8-27B 浮点源模型", SOURCE)]


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "watcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                result[key] = value
    return result


def alive(pid: int) -> bool:
    try:
        state = subprocess.check_output(["ps", "-p", str(pid), "-o", "stat="], text=True).strip()
    except subprocess.CalledProcessError:
        return False
    return bool(state) and not state.startswith("Z")


def active_roots() -> int:
    output = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for line in output.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2 or parts[0].startswith("Z"):
            continue
        try:
            argv = shlex.split(parts[1])
        except ValueError:
            continue
        if len(argv) >= 2 and argv[0] == "bash" and "code/research_propagation/run_" in argv[1] and argv[1].endswith(".sh"):
            count += 1
        elif "resume_qwen3_32b_spcr_quality_20261026.py" in parts[1]:
            count += 1
    return count


def active_gpu_programs() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return len({line.strip() for line in output.splitlines() if line.strip().isdigit()})


def free_gpus(min_free_gib: int = 40) -> list[int]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    candidates = []
    for row in rows.splitlines():
        index, free = [part.strip() for part in row.split(",", 1)]
        if int(index) in ALLOWED_GPU_IDS and int(free) >= min_free_gib * 1024:
            candidates.append((int(free), int(index)))
    return [index for _, index in sorted(candidates, reverse=True)]


def complete_result(output: Path, task: Task) -> bool:
    try:
        receipt = (output / "COMPLETED.txt").read_text(encoding="utf-8")
        payload = json.loads((output / f"{task.key}.json").read_text(encoding="utf-8"))
        samples = (output / f"{task.key}_samples.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, json.JSONDecodeError):
        return False
    generation = payload.get("generation") or {}
    return (
        "status=complete" in receipt
        and payload.get("complete") is True
        and payload.get("task") == "ifeval"
        and payload.get("model_key") == task.key
        and payload.get("lm_eval_version") == "0.4.4"
        and int(payload.get("num_prompts", 0)) == 541
        and generation.get("enable_thinking") is True
        and generation.get("think_end_token") == "</think>"
        and len(samples) == 541
    )


def existing_result(task: Task) -> Path | None:
    for output in sorted(RESULTS.glob(f"{task.key}_*"), key=lambda path: path.stat().st_mtime, reverse=True):
        if complete_result(output, task):
            return output
    return None


def running_result(task: Task) -> tuple[int, list[int], Path] | None:
    rows = subprocess.check_output(["ps", "-eo", "pid=,stat=,args="], text=True)
    for row in rows.splitlines():
        fields = row.strip().split(maxsplit=2)
        if len(fields) != 3 or fields[1].startswith("Z"):
            continue
        try:
            pid = int(fields[0])
            argv = shlex.split(fields[2])
            if not any(arg.endswith("evaluate_ifeval_lm_eval_cached_20261023.py") for arg in argv):
                continue
            if argv[argv.index("--model-key") + 1] != task.key:
                continue
            output = Path(argv[argv.index("--output") + 1]).parent
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            visible = next(item.decode().split("=", 1)[1] for item in env if item.startswith(b"CUDA_VISIBLE_DEVICES="))
            gpus = [int(item) for item in visible.split(",") if item.strip().isdigit()]
            if not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
                return pid, gpus, output
        except (OSError, StopIteration, ValueError, IndexError):
            continue
    return None


def queue_output(queue: Path) -> Path | None:
    receipt = read_kv(queue / "DISPATCHED.txt")
    return Path(receipt["output"]) if receipt.get("output") else None


def wait_terminal(queue: Path) -> tuple[bool, Path | None]:
    while not (queue / "DISPATCHED.txt").is_file() and not (queue / "SKIPPED.txt").is_file():
        time.sleep(60)
    output = queue_output(queue)
    if output is None:
        note(f"dependency skipped or has no output path: {queue.name}")
        return False, None
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    ok = (output / "COMPLETED.txt").is_file()
    note(f"dependency {'complete' if ok else 'failed'}: {output}")
    return ok, output


def run_ifeval(tasks: list[Task]) -> tuple[list[str], list[str]]:
    pending = list(tasks)
    active: dict[int, tuple[Task, list[int], Path, subprocess.Popen[bytes] | None]] = {}
    completed: list[str] = []
    failed: list[str] = []

    for task in list(pending):
        prior = existing_result(task)
        if prior:
            completed.append(task.key)
            pending.remove(task)
            note(f"already complete with protocol-verified result: {task.key} -> {prior}")
            continue
        running = running_result(task)
        if running:
            pid, gpus, output = running
            active[pid] = (task, gpus, output, None)
            pending.remove(task)
            note(f"adopted running result: {task.key} pid={pid} gpus={gpus}")

    while pending or active:
        for pid, (task, _, output, proc) in list(active.items()):
            if proc is not None and proc.poll() is None:
                continue
            if proc is None and alive(pid):
                continue
            deadline = time.time() + 60
            while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file() and time.time() < deadline:
                time.sleep(2)
            if complete_result(output, task):
                completed.append(task.key)
                note(f"IFEval complete: {task.key}")
            else:
                failed.append(task.key)
                note(f"IFEval failed or has invalid protocol receipt: {task.key}")
            del active[pid]

        reserved = {gpu for _, gpus, _, _ in active.values() for gpu in gpus}
        while (
            pending
            and len(active) < 2
            and active_roots() < MAX_ACTIVE_GPU_PROGRAMS
            and active_gpu_programs() < MAX_ACTIVE_GPU_PROGRAMS
        ):
            task = pending[0]
            gpus = [gpu for gpu in free_gpus() if gpu not in reserved][:2]
            if len(gpus) < 2:
                break
            output = RESULTS / f"{task.key}_{time.strftime('%Y%m%d-%H%M%S')}"
            output.mkdir(parents=True, exist_ok=False)
            task_log = QUEUE / f"{task.key}.launcher.log"
            with task_log.open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(
                    ["bash", str(RUNNER), ",".join(map(str, gpus)), task.key, task.condition,
                     str(task.checkpoint), str(output), "36GiB"],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            active[proc.pid] = (task, gpus, output, proc)
            pending.pop(0)
            reserved.update(gpus)
            (QUEUE / task.key).mkdir(parents=True, exist_ok=True)
            (QUEUE / task.key / "DISPATCHED.txt").write_text(
                f"pid={proc.pid}\ngpus={','.join(map(str, gpus))}\ncheckpoint={task.checkpoint}\n"
                f"output={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                encoding="utf-8",
            )
            note(f"dispatched {task.key} pid={proc.pid} gpus={gpus} output={output}")

        if pending or active:
            time.sleep(30)
    return completed, failed


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if (QUEUE / "COMPLETED.txt").is_file():
        return
    with (QUEUE / "dispatch.lock").open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        (QUEUE / "watcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        (QUEUE / "watcher_state.txt").write_text(
            f"pid={os.getpid()}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n", encoding="utf-8"
        )
        if not SOURCE.joinpath("config.json").is_file():
            raise FileNotFoundError(SOURCE / "config.json")
        note("waiting for the Qwen3.8-27B anchor and SPCR main-table runs before using one of the six test slots for IFEval")
        completed: list[str] = []
        failed: list[str] = []
        anchor_ok, anchor_output = wait_terminal(ANCHOR_QUEUE)
        anchor_checkpoint = None
        if anchor_ok and anchor_output is not None:
            checkpoint_file = anchor_output / "checkpoint_path.txt"
            if checkpoint_file.is_file():
                candidate = Path(checkpoint_file.read_text(encoding="utf-8").strip())
                if (candidate / "config.json").is_file():
                    anchor_checkpoint = candidate
        spcr_ok, spcr_output = wait_terminal(SPCR_QUEUE)

        remaining: list[Task] = []
        if anchor_checkpoint is not None:
            remaining.append(Task("qwen3_8_27b_anchor_ifeval", "Qwen3.8-27B AutoRound完整量化锚点", anchor_checkpoint))
        else:
            failed.append("qwen3_8_27b_anchor_ifeval")
            note("anchor checkpoint unavailable; leaving its IFEval cell unresolved")
        if spcr_ok and spcr_output is not None:
            spcr_checkpoint = spcr_output / "quality/quality/final/model"
            if (spcr_checkpoint / "config.json").is_file():
                remaining.append(Task("qwen3_8_27b_spcr_ifeval", "Qwen3.8-27B 完整SPCR模型", spcr_checkpoint))
            else:
                failed.append("qwen3_8_27b_spcr_ifeval")
                note("SPCR checkpoint config missing; leaving its IFEval cell unresolved")
        else:
            failed.append("qwen3_8_27b_spcr_ifeval")
            note("SPCR recovery failed or skipped; leaving its IFEval cell unresolved")

        source_completed, source_failed = run_ifeval(TASKS)
        completed.extend(source_completed)
        failed.extend(source_failed)
        more_completed, more_failed = run_ifeval(remaining)
        completed.extend(more_completed)
        failed.extend(more_failed)
        status = "complete" if len(set(completed)) == 3 and not failed else "partial"
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={status}\ncompleted={','.join(sorted(set(completed)))}\n"
            f"failed_or_unresolved={','.join(sorted(set(failed)))}\n"
            f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
