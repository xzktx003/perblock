#!/usr/bin/env python3
"""Queue pinned Qwen3-32B SPCR accuracy re-evaluations behind the small-model IFEval batch."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
TABLE1_QUEUE = RESULTS / "logs/qwen_table1_ifeval_missing_20261025"
QUEUE = RESULTS / "logs/qwen32_lm_eval044_rescore_after_small_table1_20261025"
RUNNER = PROJECT / "code/research_propagation/run_qwen32_six_tasks_lm_eval_0_4_4_20261025.sh"
EXPECTED_SMALL_TASKS = 9
MAX_EXPERIMENT_ROOTS = 6
MIN_FREE_GIB = 30

TASKS = (
    "qwen3_32b_spcr_e13_b035g055_canary2p2_20261023-211500",
    "qwen3_32b_spcr_e13_b035g060_20261024-032418",
)


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "watcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.is_file():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            result[key] = value
    return result


def active_roots() -> int:
    rows = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for row in rows.splitlines():
        fields = row.strip().split(maxsplit=1)
        if len(fields) != 2 or fields[0].startswith("Z"):
            continue
        try:
            argv = shlex.split(fields[1])
        except ValueError:
            continue
        if len(argv) >= 2 and argv[0] == "bash" and "/code/research_propagation/run_" in argv[1] and argv[1].endswith(".sh"):
            count += 1
    return count


def available_gpus(min_free_gib: int, reserved: set[int]) -> list[int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    candidates: list[tuple[int, int, int]] = []
    for line in output.splitlines():
        index, free_mib, utilization = (int(item.strip()) for item in line.split(","))
        if index not in reserved and free_mib >= min_free_gib * 1024:
            candidates.append((utilization, -free_mib, index))
    return [index for _, _, index in sorted(candidates)]


def wait_for_small_model_batch() -> None:
    manifest_path = TABLE1_QUEUE / "early_small_model_task_manifest.json"
    full_queue_complete = TABLE1_QUEUE / "COMPLETED.txt"
    while not manifest_path.is_file() and not full_queue_complete.is_file():
        note("waiting for the Table-1 dispatcher to publish its 4B/8B/14B task manifest")
        time.sleep(60)
    if not manifest_path.is_file():
        note("Table-1 queue already reached terminal state before the small-model manifest was written")
        return

    tasks = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(tasks) != EXPECTED_SMALL_TASKS:
        raise RuntimeError(f"expected {EXPECTED_SMALL_TASKS} early small-model tasks, found {len(tasks)}")
    note(f"waiting for all {len(tasks)} Qwen 4B/8B/14B IFEval tasks to become terminal")
    for task in tasks:
        task_root = TABLE1_QUEUE / task["model_key"]
        while True:
            if (task_root / "SKIPPED_EXISTING.txt").is_file() or (task_root / "SKIPPED.txt").is_file():
                break
            receipt = read_kv(task_root / "DISPATCHED.txt")
            output = Path(receipt["output"]) if receipt.get("output") else None
            if output is not None and ((output / "COMPLETED.txt").is_file() or (output / "FAILED.txt").is_file()):
                break
            time.sleep(60)

    watcher_log = TABLE1_QUEUE / "watcher.log"
    while not watcher_log.is_file() or not any(
        "early small-model IFEval batch terminal:" in line
        for line in watcher_log.read_text(encoding="utf-8").splitlines()
    ):
        time.sleep(60)
    note("early small-model batch is terminal; waiting for safe GPU slots")


def run_rescores() -> tuple[list[str], list[str]]:
    pending = list(TASKS)
    active: dict[int, tuple[str, list[int], subprocess.Popen[bytes]]] = {}
    completed: list[str] = []
    failed: list[str] = []
    reserved: set[int] = set()

    while pending or active:
        for pid, (label, gpus, process) in list(active.items()):
            if process.poll() is None:
                continue
            receipt_dir = QUEUE / label
            deadline = time.time() + 60
            while not ((receipt_dir / "COMPLETED.txt").is_file() or (receipt_dir / "FAILED.txt").is_file()):
                if time.time() >= deadline:
                    (receipt_dir / "FAILED.txt").write_text(
                        "status=failed\nreason=runner_exited_without_terminal_receipt\n",
                        encoding="utf-8",
                    )
                    break
                time.sleep(2)
            if (receipt_dir / "COMPLETED.txt").is_file():
                completed.append(label)
                note(f"pinned lm-eval rescore completed: {label} gpus={gpus}")
            else:
                failed.append(label)
                note(f"pinned lm-eval rescore failed: {label} gpus={gpus}")
            reserved.difference_update(gpus)
            del active[pid]

        if pending and active_roots() < MAX_EXPERIMENT_ROOTS:
            gpus = available_gpus(MIN_FREE_GIB, reserved)
            if len(gpus) >= 4:
                label = pending.pop(0)
                selected = gpus[:4]
                task_root = QUEUE / label
                task_root.mkdir(parents=True, exist_ok=True)
                log = (task_root / "stdout.log").open("ab")
                process = subprocess.Popen(
                    ["bash", str(RUNNER), ",".join(map(str, selected)), label],
                    cwd=PROJECT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                log.close()
                active[process.pid] = (label, selected, process)
                reserved.update(selected)
                (task_root / "DISPATCHED.txt").write_text(
                    f"pid={process.pid}\ngpus={','.join(map(str, selected))}\n"
                    f"started_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                note(f"dispatched pinned lm-eval rescore: {label} pid={process.pid} gpus={selected}")
                time.sleep(3)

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
            f"pid={os.getpid()}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        wait_for_small_model_batch()
        completed, failed = run_rescores()
        status = "complete" if len(completed) == len(TASKS) and not failed else "partial"
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={status}\nexpected={len(TASKS)}\ncompleted={len(completed)}\n"
            f"failed={len(failed)}\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        note(f"rescore queue terminal: status={status} completed={completed} failed={failed}")


if __name__ == "__main__":
    main()
