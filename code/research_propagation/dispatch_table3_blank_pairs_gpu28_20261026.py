#!/usr/bin/env python3
"""Benchmark exact Table 1 anchor/SPCR pairs for the remaining Table 3 rows."""

from __future__ import annotations

import json
import fcntl
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOGS = RESULTS / "logs"
QUEUE = LOGS / "table3_blank_pairs_gpu28_20261026-1928"
RUNNER = PROJECT / "code/research_propagation/run_table3_deployment_pair_20261024.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
QWEN_IFEVAL = Path(os.environ.get(
    "QWEN_TABLE1_IFEVAL_QUEUE", str(LOGS / "qwen_table1_ifeval_missing_20261025")
))
QWEN27_IFEVAL = Path(os.environ.get(
    "QWEN27_IFEVAL_QUEUE", str(LOGS / "qwen3_8_27b_ifeval_gpu28_20261026-191458")
))
LLAMA70_IFEVAL = Path(os.environ.get(
    "LLAMA70_IFEVAL_QUEUE", str(LOGS / "llama31_70b_ifeval_gpu28_20261026-191458")
))
QWEN27_ANCHOR = LOGS / "qwen3_8_27b_autoround_gpu28_20261026-191458"
QWEN27_SOURCE = LOGS / "qwen3_8_27b_source_gpu28_20261026-191458"
QWEN27_SPCR = LOGS / "qwen3_8_27b_spcr_gpu28_20261026-191458"
LLAMA70_ANCHOR = Path(os.environ.get(
    "LLAMA70_AUTOROUND_QUEUE", str(LOGS / "llama31_70b_autoround_gpu28_20261026-191458")
))
LLAMA70_SPCR = Path(os.environ.get(
    "LLAMA70_SPCR_QUEUE", str(LOGS / "llama31_70b_spcr_gpu28_20261026-191458")
))
MAX_ACTIVE_GPU_PROGRAMS = 6
ALLOWED_GPU_IDS = (0, 1, 2, 3, 4, 7)


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value
    return values


def wait_file(path: Path) -> None:
    while not path.is_file() or path.stat().st_size == 0:
        time.sleep(60)


def wait_queue(queue: Path) -> tuple[bool, Path | None]:
    while not (queue / "DISPATCHED.txt").is_file() and not (queue / "SKIPPED.txt").is_file():
        time.sleep(60)
    if (queue / "SKIPPED.txt").is_file():
        note(f"upstream skipped: {queue}")
        return False, None
    receipt = read_kv(queue / "DISPATCHED.txt")
    output_value = receipt.get("output", "")
    if not output_value:
        note(f"upstream receipt lacks output: {queue}")
        return False, None
    output = Path(output_value)
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    if (output / "FAILED.txt").is_file():
        note(f"upstream failed: {output}")
        return False, output
    note(f"upstream complete: {output}")
    return True, output


def checkpoint_from_queue(queue: Path) -> Path | None:
    ok, output = wait_queue(queue)
    if not ok or output is None:
        return None
    path_file = output / "checkpoint_path.txt"
    if not path_file.is_file():
        note(f"completed queue lacks checkpoint_path.txt: {output}")
        return None
    checkpoint = Path(path_file.read_text(encoding="utf-8").strip())
    if not (checkpoint / "config.json").is_file():
        note(f"checkpoint config missing: {checkpoint}")
        return None
    return checkpoint


def active_gpu_pids() -> set[str]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return {line.strip() for line in output.splitlines() if line.strip().isdigit()}


def active_task_roots() -> int:
    rows = subprocess.check_output(["ps", "-eo", "pid=,stat=,args="], text=True)
    count = 0
    for row in rows.splitlines():
        fields = row.strip().split(maxsplit=2)
        if len(fields) != 3 or fields[1].startswith("Z"):
            continue
        try:
            argv = shlex.split(fields[2])
        except ValueError:
            continue
        if (
            len(argv) >= 2
            and argv[0] == "bash"
            and "code/research_propagation/run_" in argv[1]
            and argv[1].endswith(".sh")
        ) or "resume_qwen3_32b_spcr_quality_20261026.py" in fields[2]:
            count += 1
    return count


def active_task_count() -> int:
    return max(len(active_gpu_pids()), active_task_roots())


def free_gpus() -> list[int]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True
    )
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    active_uuids = {row.strip() for row in apps.splitlines() if row.strip()}
    available = []
    for gpu, row in enumerate(rows.splitlines()):
        if gpu not in ALLOWED_GPU_IDS:
            continue
        uuid, used_text = [part.strip() for part in row.split(",", 1)]
        if used_text.isdigit() and int(used_text) <= 2048 and uuid not in active_uuids:
            available.append(gpu)
    return available


def quality_pair(
    model: str, group: str, anchor: Path, spcr: Path, summary_path: Path
) -> tuple[str, str, list[dict[str, Any]]] | None:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        note(f"quality summary unavailable for {model}: {exc}")
        return None
    accepted = sorted(int(value) for value in summary.get("accepted_blocks", []))
    if summary.get("status") != "complete" or not accepted:
        note(f"no accepted, complete SPCR output for {model}; keep Table 3 SPCR row blank")
        return None
    if not (anchor / "config.json").is_file() or not (spcr / "config.json").is_file():
        note(f"missing paired checkpoint config for {model}")
        return None
    composition_path = spcr.parent / "composition_manifest.json"
    if composition_path.is_file():
        composition = json.loads(composition_path.read_text(encoding="utf-8"))
        if accepted != sorted(int(value) for value in composition.get("accepted_blocks", [])):
            note(f"accepted-block provenance mismatch for {model}")
            return None
    bits = summary.get("effective_average_bits") or summary.get("effective_bits")
    if bits is None:
        for path in (
            spcr / "effective_bitwidth.json",
            spcr.parent / "effective_bitwidth.json",
            summary_path.parent / "effective_bitwidth.json",
        ):
            if not path.is_file():
                continue
            audit = json.loads(path.read_text(encoding="utf-8"))
            bits = (
                audit.get("packed_checkpoint", {}).get("effective_average_bits")
                or audit.get("effective_average_bits")
            )
            if bits is not None:
                break
    if bits is None:
        note(f"effective bitwidth audit unavailable for {model}")
        return None
    specs = [
        {
            "label": f"{model} AutoRound W3A16/G128 anchor",
            "model": model,
            "method": "AutoRound anchor",
            "path": str(anchor),
            "accepted_blocks": [],
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": float(bits),
        },
        {
            "label": f"{model} fused SPCR main checkpoint",
            "model": model,
            "method": "fused SPCR E13",
            "path": str(spcr),
            "accepted_blocks": accepted,
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": float(bits),
        },
    ]
    return model, group, specs


def write_specs(task: tuple[str, str, list[dict[str, Any]]]) -> Path:
    _, group, specs = task
    path = QUEUE / f"{group}_model_specs.json"
    path.write_text(json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def launch(task: tuple[str, str, list[dict[str, Any]]], gpu: int) -> tuple[str, str, Path, subprocess.Popen[bytes]]:
    model, group, _ = task
    specs = write_specs(task)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = f"table3_{group}_{stamp}"
    output = RESULTS / label
    output.mkdir(parents=True, exist_ok=False)
    log_path = QUEUE / f"{label}.launcher.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            ["bash", str(RUNNER), str(gpu), label, str(specs), str(output)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (QUEUE / group).mkdir(parents=True, exist_ok=True)
    (QUEUE / group / "DISPATCHED.txt").write_text(
        f"status=dispatched\nmodel={model}\ngpu={gpu}\nrunner_pid={proc.pid}\nlabel={label}\n"
        f"output={output}\nmodel_specs={specs}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    note(f"dispatched exact Table 1 pair {model} on isolated GPU {gpu}, pid={proc.pid}")
    return model, group, output, proc


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if (QUEUE / "COMPLETED.txt").is_file():
        return
    with (QUEUE / "dispatch.lock").open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        main_locked()


def main_locked() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    if (QUEUE / "COMPLETED.txt").is_file():
        return
    (QUEUE / "watcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
    (QUEUE / "watcher_state.txt").write_text(
        f"pid={os.getpid()}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    if not RUNNER.is_file():
        raise FileNotFoundError(RUNNER)

    note("waiting until all main accuracy and IFEval queues reach terminal states")
    for queue in (QWEN27_SOURCE, QWEN27_ANCHOR, QWEN27_SPCR, LLAMA70_ANCHOR, LLAMA70_SPCR):
        wait_queue(queue)
    while not (QWEN_IFEVAL / "COMPLETED.txt").is_file() and not (QWEN_IFEVAL / "FAILED.txt").is_file():
        time.sleep(60)
    for queue in (QWEN27_IFEVAL, LLAMA70_IFEVAL):
        while not (queue / "COMPLETED.txt").is_file() and not (queue / "FAILED.txt").is_file():
            time.sleep(60)

    qwen27_anchor = checkpoint_from_queue(QWEN27_ANCHOR)
    llama70_anchor = checkpoint_from_queue(LLAMA70_ANCHOR)
    qwen27_spcr_output = Path(read_kv(QWEN27_SPCR / "DISPATCHED.txt").get("output", ""))
    llama70_spcr_output = Path(read_kv(LLAMA70_SPCR / "DISPATCHED.txt").get("output", ""))
    tasks: list[tuple[str, str, list[dict[str, Any]]]] = []

    static_pairs = [
        (
            "Qwen3-32B", "table3_qwen3_32b",
            PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model",
            RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/result_summary.json",
        ),
        (
            "Llama2-7B", "table3_llama2_7b",
            RESULTS / "llama2_7b_autoround_w3a16g128_20261021-1850",
            RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930/quality/quality/final/model",
            RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930/quality/result_summary.json",
        ),
        (
            "Llama3.1-8B-Instruct", "table3_llama31_8b",
            PROJECT / "code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model",
            PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model",
            PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/result_summary.json",
        ),
    ]
    for model, group, anchor, spcr, summary in static_pairs:
        task = quality_pair(model, group, anchor, spcr, summary)
        if task:
            tasks.append(task)
    if qwen27_anchor and qwen27_spcr_output:
        task = quality_pair(
            "Qwen3.8-27B", "table3_qwen3_8_27b", qwen27_anchor,
            qwen27_spcr_output / "quality/quality/final/model",
            qwen27_spcr_output / "quality/result_summary.json",
        )
        if task:
            tasks.append(task)
    if llama70_anchor and llama70_spcr_output:
        task = quality_pair(
            "Llama3.1-70B-Instruct", "table3_llama31_70b", llama70_anchor,
            llama70_spcr_output / "quality/quality/final/model",
            llama70_spcr_output / "quality/result_summary.json",
        )
        if task:
            tasks.append(task)

    pending = list(tasks)
    active: dict[int, tuple[str, str, Path, subprocess.Popen[bytes]]] = {}
    completed: list[str] = []
    failed: list[str] = []
    while pending or active:
        for pid, (model, group, output, proc) in list(active.items()):
            if proc.poll() is None:
                continue
            if (output / "COMPLETED.txt").is_file():
                completed.append(model)
                note(f"Table 3 pair complete: {model}; {output}")
            else:
                failed.append(model)
                note(f"Table 3 pair failed: {model}; {output}")
            del active[pid]

        if pending and active_task_count() < MAX_ACTIVE_GPU_PROGRAMS:
            candidates = free_gpus()
            if candidates:
                time.sleep(15)
                candidates = [gpu for gpu in candidates if gpu in free_gpus()]
                launch_budget = MAX_ACTIVE_GPU_PROGRAMS - active_task_count()
                launched_count = 0
                while (
                    candidates
                    and pending
                    and launched_count < launch_budget
                    and active_task_count() < MAX_ACTIVE_GPU_PROGRAMS
                ):
                    task = pending.pop(0)
                    launched = launch(task, candidates.pop(0))
                    active[launched[3].pid] = launched
                    launched_count += 1
                    time.sleep(3)
        if pending or active:
            time.sleep(60)

    missing = sorted(model for model, _, _ in tasks if model not in completed)
    state = "complete" if not missing and not failed else "partial"
    (QUEUE / "COMPLETED.txt").write_text(
        f"status={state}\nexpected_pairs={len(tasks)}\ncompleted_pairs={len(completed)}\n"
        f"failed_pairs={len(failed)}\nmissing_or_failed={','.join(missing)}\n"
        f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    if missing:
        (QUEUE / "PARTIAL.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
