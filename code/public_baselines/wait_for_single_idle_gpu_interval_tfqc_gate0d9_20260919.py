#!/usr/bin/env python3
"""Wait for one idle GPU at a fixed interval, then run the frozen CRPG gate.

The watcher intentionally owns only the pre-launch phase.  Once the runner is
started it waits for that process to exit and does not rescan GPUs during the
experiment.  A single physical GPU is selected and passed through to the
runner; no process is killed or migrated.
"""

from __future__ import annotations

import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import time
from io import StringIO


ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "code/public_baselines/run_tfqc_context_risk_profile_gate0d1_20260918-211255.sh"
POLL_INTERVAL_SECONDS = 30 * 60
GPU_MEMORY_LIMIT_MIB = 1024
RUN_ID_PREFIX = os.environ.get("TFQC_CONTEXT_RISK_RUN_ID_PREFIX", "gate0d9")
RUN_LABEL = os.environ.get("TFQC_CONTEXT_RISK_RUN_LABEL", "Gate-0D9")
LOG_PATH = Path(
    os.environ.get(
        "TFQC_CONTEXT_RISK_WATCH_LOG",
        str(ROOT / "code/public_baselines/results/tfqc_context_risk_gate0d9_watcher.log"),
    )
)


def _nvidia_smi(*arguments: str) -> str:
    result = subprocess.run(
        ["nvidia-smi", *arguments],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _gpu_rows() -> list[tuple[str, int]]:
    output = _nvidia_smi(
        "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"
    )
    rows: list[tuple[str, int]] = []
    for row in csv.reader(StringIO(output)):
        if len(row) != 2:
            continue
        index, memory = (value.strip() for value in row)
        if index.isdecimal() and memory.isdecimal():
            rows.append((index, int(memory)))
    return rows


def _gpu_compute_pids(gpu_index: str) -> set[int]:
    output = _nvidia_smi(
        "--query-compute-apps=pid", "--format=csv,noheader", "-i", gpu_index
    )
    return {int(line.strip()) for line in output.splitlines() if line.strip().isdecimal()}


def _first_idle_gpu() -> str | None:
    for gpu_index, memory_used in _gpu_rows():
        if memory_used <= GPU_MEMORY_LIMIT_MIB and not _gpu_compute_pids(gpu_index):
            return gpu_index
    return None


def _log(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"{datetime.now().astimezone().isoformat()} {message}\n")
        handle.flush()


def _launch_on(gpu_index: str) -> int:
    run_id = f"{RUN_ID_PREFIX}_{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')}"
    environment = os.environ.copy()
    environment.update(
        {
            "TFQC_CONTEXT_RISK_RUN_ID": run_id,
            "TFQC_CONTEXT_RISK_RUN_LABEL": RUN_LABEL,
            "TFQC_CONTEXT_RISK_PHYSICAL_GPU": gpu_index,
        }
    )
    _log(f"idle GPU {gpu_index} found; launching {RUN_LABEL} as {run_id}")
    completed = subprocess.run(["bash", str(RUNNER)], cwd=ROOT, env=environment)
    _log(f"{run_id} runner exited with returncode={completed.returncode}")
    return completed.returncode


def main() -> int:
    if not RUNNER.is_file():
        _log(f"runner missing: {RUNNER}")
        return 2
    _log(
        f"watcher started; polling every {POLL_INTERVAL_SECONDS}s; "
        f"memory_limit_mib={GPU_MEMORY_LIMIT_MIB}; one physical GPU only"
    )
    while True:
        try:
            gpu_index = _first_idle_gpu()
        except (OSError, subprocess.CalledProcessError) as exc:
            _log(f"GPU scan failed: {exc!r}; retrying after interval")
            gpu_index = None
        if gpu_index is not None:
            return _launch_on(gpu_index)
        # No output or GPU scan while this sleep is active.  The next scan is
        # exactly one interval later, as requested by the experiment protocol.
        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
