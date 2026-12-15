#!/usr/bin/env python3
"""Run the missing Qwen3.8-27B anchor/SPCR deployment pair after recovery."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from pathlib import Path


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOGS = RESULTS / "logs"
QUEUE = Path(os.environ.get("QWEN27_TABLE3_QUEUE", str(LOGS / "qwen3_8_27b_table3_maskfix_20261026")))
ANCHOR_QUEUE = Path(os.environ.get("QWEN27_ANCHOR_QUEUE", str(LOGS / "qwen3_8_27b_autoround_maskfix_retry_20261026")))
SPCR_QUEUE = Path(os.environ.get("QWEN27_SPCR_QUEUE", str(LOGS / "qwen3_8_27b_spcr_e13_maskfix_20261026")))
RUNNER = PROJECT / "code/research_propagation/run_table3_deployment_pair_20261024.sh"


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


def wait_terminal(queue: Path) -> tuple[bool, Path | None]:
    while not (queue / "DISPATCHED.txt").is_file() and not (queue / "SKIPPED.txt").is_file():
        time.sleep(60)
    receipt = read_kv(queue / "DISPATCHED.txt")
    if not receipt.get("output"):
        note(f"dependency skipped or missing output: {queue.name}")
        return False, None
    output = Path(receipt["output"])
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    ok = (output / "COMPLETED.txt").is_file()
    note(f"dependency {'complete' if ok else 'failed'}: {output}")
    return ok, output


def active_roots() -> int:
    rows = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for line in rows.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2 or parts[0].startswith("Z"):
            continue
        if "/code/research_propagation/run_" in parts[1] and parts[1].endswith(".sh"):
            count += 1
    return count


def idle_gpu() -> int | None:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    active_uuids = {line.strip() for line in apps.splitlines() if line.strip()}
    for row in rows.splitlines():
        index, uuid, used = [part.strip() for part in row.split(",", 2)]
        if int(used) <= 2048 and uuid not in active_uuids:
            return int(index)
    return None


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if (QUEUE / "COMPLETED.txt").is_file() or (QUEUE / "SKIPPED.txt").is_file():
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
        anchor_ok, anchor_output = wait_terminal(ANCHOR_QUEUE)
        spcr_ok, spcr_output = wait_terminal(SPCR_QUEUE)
        if not anchor_ok or not spcr_ok or anchor_output is None or spcr_output is None:
            (QUEUE / "SKIPPED.txt").write_text(
                "status=skipped\nreason=anchor_or_spcr_recovery_incomplete\n",
                encoding="utf-8",
            )
            return

        checkpoint_file = anchor_output / "checkpoint_path.txt"
        anchor = Path(checkpoint_file.read_text(encoding="utf-8").strip()) if checkpoint_file.is_file() else None
        spcr = spcr_output / "quality/quality/final/model"
        summary_path = spcr_output / "quality/result_summary.json"
        if anchor is None or not (anchor / "config.json").is_file() or not (spcr / "config.json").is_file():
            raise FileNotFoundError("Qwen3.8-27B recovered checkpoints are incomplete")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        accepted = sorted(int(value) for value in summary.get("accepted_blocks", []))
        bits = summary.get("effective_average_bits") or summary.get("effective_bits")
        if summary.get("status") != "complete" or not accepted or bits is None:
            raise ValueError("Qwen3.8-27B SPCR summary lacks complete accepted-block/bitwidth evidence")

        specs = [
            {
                "label": "Qwen3.8-27B AutoRound W3A16/G128 anchor",
                "path": str(anchor),
                "accepted_blocks": [],
                "representation": "packed",
                "comparison_group": "table3_qwen3_8_27b",
                "effective_bitwidth": float(bits),
                "model": "Qwen3.8-27B",
                "method": "AutoRound anchor",
            },
            {
                "label": "Qwen3.8-27B fused SPCR E13",
                "path": str(spcr),
                "accepted_blocks": accepted,
                "representation": "packed",
                "comparison_group": "table3_qwen3_8_27b",
                "effective_bitwidth": float(bits),
                "model": "Qwen3.8-27B",
                "method": "fused SPCR E13",
            },
        ]
        specs_path = QUEUE / "table3_qwen3_8_27b_model_specs.json"
        specs_path.write_text(json.dumps(specs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        note(f"prepared deployment comparison: accepted_blocks={accepted}, effective_bits={bits}")
        while True:
            gpu = idle_gpu()
            if gpu is not None and active_roots() < 6:
                break
            time.sleep(30)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        label = f"table3_qwen3_8_27b_{stamp}"
        output = RESULTS / label
        output.mkdir(parents=True, exist_ok=False)
        log_path = QUEUE / f"{label}.launcher.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                ["bash", str(RUNNER), str(gpu), label, str(specs_path), str(output)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        (QUEUE / "DISPATCHED.txt").write_text(
            f"status=dispatched\ngpu={gpu}\nlabel={label}\nrunner_pid={proc.pid}\n"
            f"output={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        note(f"dispatched Qwen3.8-27B Table-3 pair on idle GPU {gpu}, pid={proc.pid}")
        while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
            time.sleep(60)
        status = "complete" if (output / "COMPLETED.txt").is_file() else "failed"
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={status}\noutput={output}\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
