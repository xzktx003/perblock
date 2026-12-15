#!/usr/bin/env python3
"""Wait for one idle GPU using process-exit events, then exec the frozen CRPG runner."""

from __future__ import annotations

import csv
import ctypes
from datetime import datetime
import errno
import os
import select
import subprocess
import sys
import time
from io import StringIO
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "code/public_baselines/run_tfqc_context_risk_profile_gate0d1_20260918-211255.sh"
RUN_ID_PREFIX = os.environ.get("TFQC_CONTEXT_RISK_RUN_ID_PREFIX", "gate0d6")
RUN_LABEL = os.environ.get("TFQC_CONTEXT_RISK_RUN_LABEL", "Gate-0D6")
GPU_MEMORY_LIMIT_MIB = 1024
MAX_WAIT_SECONDS = 4 * 60 * 60
GPU_STABILITY_SECONDS = 5 * 60
PIDFD_OPEN_SYSCALL = 434


def _nvidia_smi(*arguments: str) -> str:
    result = subprocess.run(
        ["nvidia-smi", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _gpu_rows() -> list[tuple[str, int]]:
    output = _nvidia_smi("--query-gpu=index,memory.used", "--format=csv,noheader,nounits")
    rows: list[tuple[str, int]] = []
    for row in csv.reader(StringIO(output)):
        if len(row) != 2:
            continue
        index, memory = (value.strip() for value in row)
        if index.isdecimal() and memory.isdecimal():
            rows.append((index, int(memory)))
    return rows


def _gpu_compute_pids(gpu_index: str) -> set[int]:
    output = _nvidia_smi("--query-compute-apps=pid", "--format=csv,noheader", "-i", gpu_index)
    return {int(line.strip()) for line in output.splitlines() if line.strip().isdecimal()}


def _all_compute_pids() -> set[int]:
    output = _nvidia_smi("--query-compute-apps=pid", "--format=csv,noheader")
    return {int(line.strip()) for line in output.splitlines() if line.strip().isdecimal()}


def _first_idle_gpu() -> str | None:
    for gpu_index, memory_used in _gpu_rows():
        if memory_used <= GPU_MEMORY_LIMIT_MIB and not _gpu_compute_pids(gpu_index):
            return gpu_index
    return None


def _is_idle_gpu(gpu_index: str) -> bool:
    memory_used = dict(_gpu_rows()).get(gpu_index)
    return memory_used is not None and memory_used <= GPU_MEMORY_LIMIT_MIB and not _gpu_compute_pids(gpu_index)


def _wait_for_any_exit(pids: set[int], deadline: float) -> bool:
    remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
    poller = select.poll()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    open_fds: list[int] = []
    stale_process_observed = False

    for pid in sorted(pids):
        fd = libc.syscall(PIDFD_OPEN_SYSCALL, pid, 0)
        if fd < 0:
            error = ctypes.get_errno()
            if error == errno.ESRCH:
                stale_process_observed = True
                continue
            raise OSError(error, os.strerror(error), f"pidfd_open({pid})")
        poller.register(fd, select.POLLIN)
        open_fds.append(fd)

    try:
        if stale_process_observed:
            return True
        return bool(poller.poll(remaining_ms))
    finally:
        for fd in open_fds:
            os.close(fd)


def _launch_on(gpu_index: str) -> None:
    run_id = f"{RUN_ID_PREFIX}_{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')}"
    environment = os.environ.copy()
    environment.update(
        {
            "TFQC_CONTEXT_RISK_RUN_ID": run_id,
            "TFQC_CONTEXT_RISK_RUN_LABEL": RUN_LABEL,
            "TFQC_CONTEXT_RISK_PHYSICAL_GPU": gpu_index,
        }
    )
    os.chdir(ROOT)
    os.execvpe("bash", ["bash", str(RUNNER)], environment)


def main() -> int:
    deadline = time.monotonic() + MAX_WAIT_SECONDS
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            gpu_index = _first_idle_gpu()
            if gpu_index is not None:
                _launch_on(gpu_index)
            print("No idle physical GPU found after four hours; no experiment was started.", file=sys.stderr)
            return 1

        gpu_index = _first_idle_gpu()
        if gpu_index is not None:
            remaining = deadline - time.monotonic()
            if remaining > GPU_STABILITY_SECONDS:
                time.sleep(GPU_STABILITY_SECONDS)
                if time.monotonic() >= deadline:
                    final_gpu = _first_idle_gpu()
                    if final_gpu is not None:
                        _launch_on(final_gpu)
                    print("No idle physical GPU found after four hours; no experiment was started.", file=sys.stderr)
                    return 1
                if _is_idle_gpu(gpu_index):
                    _launch_on(gpu_index)
            else:
                time.sleep(remaining)
                final_gpu = _first_idle_gpu()
                if final_gpu is not None:
                    _launch_on(final_gpu)
                print("No idle physical GPU found after four hours; no experiment was started.", file=sys.stderr)
                return 1

        remaining = deadline - time.monotonic()
        active_pids = _all_compute_pids()
        _wait_for_any_exit(active_pids, deadline)


if __name__ == "__main__":
    raise SystemExit(main())
