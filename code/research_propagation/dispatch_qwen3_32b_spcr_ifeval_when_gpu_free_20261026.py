#!/usr/bin/env python3
"""Use the first free server28 GPU to evaluate the ready Qwen3-32B SPCR IFEval cell."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
QUEUE = RESULTS / "logs/qwen3_32b_spcr_ifeval_when_gpu_free_20261026"
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
MODEL = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model"
MODEL_KEY = "qwen3_32b_spcr_ifeval"
CONDITION = "Qwen3-32B 完整SPCR模型"
MAX_ACTIVE_ROOTS = 8


def log(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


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


def free_gpus() -> list[int]:
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    occupied = {item.strip() for item in apps if item.strip()}
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for row in rows.splitlines():
        index, uuid, used = (part.strip() for part in row.split(","))
        if int(used) <= 2048 and uuid not in occupied:
            free.append(int(index))
    return free


def active_ifeval() -> tuple[int, Path] | None:
    rows = subprocess.check_output(["ps", "-eo", "pid=,stat=,args="], text=True)
    for row in rows.splitlines():
        fields = row.strip().split(maxsplit=2)
        if len(fields) != 3 or fields[1].startswith("Z"):
            continue
        try:
            pid = int(fields[0])
            argv = shlex.split(fields[2])
            key = argv[argv.index("--model-key") + 1]
            result = Path(argv[argv.index("--output") + 1])
        except (ValueError, IndexError):
            continue
        if any(arg.endswith("evaluate_ifeval_lm_eval_cached_20261023.py") for arg in argv) and key == MODEL_KEY:
            return pid, result.parent
    return None


def wait_result(output: Path) -> None:
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    if (output / "COMPLETED.txt").is_file():
        log(f"Qwen3-32B SPCR IFEval completed: {output}")
        (QUEUE / "COMPLETED.txt").write_text(
            f"status=complete\noutput={output}\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
    else:
        log(f"Qwen3-32B SPCR IFEval failed: {output}")
        (QUEUE / "FAILED.txt").write_text(f"status=failed\noutput={output}\n", encoding="utf-8")


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "dispatch.lock").open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return

        (QUEUE / "watcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        if not (MODEL / "config.json").is_file() or not (MODEL / "model.safetensors.index.json").is_file():
            raise FileNotFoundError(f"ready SPCR checkpoint is incomplete: {MODEL}")
        if (QUEUE / "COMPLETED.txt").is_file():
            return

        while True:
            active = active_ifeval()
            if active:
                pid, output = active
                log(f"adopted existing Qwen3-32B SPCR IFEval evaluator pid={pid} output={output}")
                wait_result(output)
                return
            if (QUEUE / "FAILED.txt").is_file():
                return
            roots = active_roots()
            available = free_gpus()
            if available and roots < MAX_ACTIVE_ROOTS:
                gpu = available[0]
                stamp = time.strftime("%Y%m%d-%H%M%S")
                output = RESULTS / f"{MODEL_KEY}_ready_checkpoint_{stamp}"
                output.mkdir(parents=True, exist_ok=False)
                log(f"dispatching {MODEL_KEY} on GPU {gpu}; active_roots_before_launch={roots}; output={output}")
                process = subprocess.Popen(
                    [
                        "bash", str(RUNNER), str(gpu), MODEL_KEY, CONDITION,
                        str(MODEL), str(output), "64GiB",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=(QUEUE / "runner.log").open("w", encoding="utf-8"),
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                (QUEUE / "DISPATCHED.txt").write_text(
                    f"pid={process.pid}\ngpu={gpu}\noutput={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                wait_result(output)
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
