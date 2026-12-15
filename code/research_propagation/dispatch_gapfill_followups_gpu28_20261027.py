#!/usr/bin/env python3
"""Continue verified blank-cell experiments while using at most six GPU cards."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
RUN_STAMP = os.environ.get("PERBLOCK_EXPERIMENT_STAMP", "20261027-170229")
INITIAL_QUEUE = Path(os.environ.get(
    "QWEN_TABLE1_IFEVAL_QUEUE",
    str(RESULTS / "logs" / f"table1_ifeval_six_card_gpu28_{RUN_STAMP}"),
))
FOLLOWUP_QUEUE = Path(os.environ.get(
    "GAPFILL_FOLLOWUP_QUEUE",
    str(RESULTS / "logs" / f"gapfill_followups_gpu28_{RUN_STAMP}"),
))
LLAMA70_ANCHOR_QUEUE = Path(os.environ.get(
    "LLAMA70_AUTOROUND_QUEUE",
    str(RESULTS / "logs" / f"llama31_70b_autoround_gpu28_{RUN_STAMP}"),
))
LLAMA70_SPCR_QUEUE = Path(os.environ.get(
    "LLAMA70_SPCR_QUEUE",
    str(RESULTS / "logs" / f"llama31_70b_spcr_gpu28_{RUN_STAMP}"),
))
RUN_IFEVAL = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
QWEN27_RESUME = PROJECT / "code/research_propagation/resume_qwen3_8_27b_autoround_six_tasks_gpu28_20261027.py"
QWEN27_SPCR_ACCURACY_RUNNER = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_six_tasks_gpu28_20261027.py"
QWEN32_ACCURACY_RESUME = PROJECT / "code/research_propagation/resume_qwen3_32b_spcr_six_tasks_gpu28_20261027.py"
QWEN32_OUT = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418"
QWEN27_ROOT = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
QWEN27_ADAPTER_DISPATCH = PROJECT / "code/research_propagation/dispatch_qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024.sh"
QWEN27_SPCR_DISPATCH = PROJECT / "code/research_propagation/dispatch_qwen3_8_27b_spcr_e13_after_preflight_20261024.sh"
QWEN27_SPCR_SCRIPT = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_e13_pipeline_20261024.sh"
QWEN27_RELOAD_DIAGNOSTIC = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_reload_diagnostic_20261029.sh"
TABLE3_RUNNER = PROJECT / "code/research_propagation/run_table3_deployment_pair_20261024.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
ALLOWED_GPUS = tuple(range(8))
MAX_ACTIVE_GPU_CARDS = 6
TASKS_6 = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")
SLEEP_SECONDS = 60
state_lock = threading.Lock()
gpu_reservation_lock = threading.Lock()
reserved_gpu_ids: set[int] = set()
state: dict[str, Any] = {
    "status": "running",
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "initial_queue": str(INITIAL_QUEUE),
    "allowed_gpus": list(ALLOWED_GPUS),
    "max_active_gpu_cards": MAX_ACTIVE_GPU_CARDS,
    "max_concurrent_experiment_lanes": MAX_ACTIVE_GPU_CARDS,
    "tasks": {},
}
qwen27_done = threading.Event()
llama31_ifeval_done = threading.Event()


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def note(message: str) -> None:
    FOLLOWUP_QUEUE.mkdir(parents=True, exist_ok=True)
    with (FOLLOWUP_QUEUE / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def save_state() -> None:
    FOLLOWUP_QUEUE.mkdir(parents=True, exist_ok=True)
    with state_lock:
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        tmp = FOLLOWUP_QUEUE / "manifest.json.tmp"
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(FOLLOWUP_QUEUE / "manifest.json")


def mark(name: str, status: str, **fields: Any) -> None:
    with state_lock:
        state["tasks"][name] = {"status": status, **fields}
    save_state()
    note(f"{name}: {status}; {fields}")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def complete_accuracy(path: Path, expected_tasks: tuple[str, ...]) -> bool:
    try:
        payload = read_json(path)
        return (
            payload.get("complete") is True
            and payload.get("lm_eval_version") == "0.4.4"
            and int(payload.get("completed_tasks", 0)) == len(expected_tasks)
            and tuple(payload.get("tasks", [])) == expected_tasks
            and set(payload.get("task_metrics", {})) == set(expected_tasks)
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False


def terminal_output(path: Path) -> bool:
    return (path / "COMPLETED.txt").is_file() or (path / "FAILED.txt").is_file()


def wait_output(path: Path, label: str) -> bool:
    note(f"waiting for {label} terminal receipt: {path}")
    while not terminal_output(path):
        time.sleep(SLEEP_SECONDS)
    return (path / "COMPLETED.txt").is_file()


def wait_dispatch_output(queue: Path, label: str) -> Path | None:
    note(f"waiting for {label} dispatch receipt: {queue}")
    while not any((queue / marker).is_file() for marker in ("DISPATCHED.txt", "SKIPPED.txt", "FAILED.txt")):
        time.sleep(SLEEP_SECONDS)
    if (queue / "SKIPPED.txt").is_file() or (queue / "FAILED.txt").is_file():
        mark(label, "skipped", queue=str(queue))
        return None
    fields = {}
    for line in (queue / "DISPATCHED.txt").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key] = value
    output = Path(fields.get("output", ""))
    if not str(output) or output == Path("."):
        raise RuntimeError(f"{label} dispatch receipt has no output path: {queue}")
    if not wait_output(output, label):
        mark(label, "failed", output=str(output))
        return None
    return output


def initial_result_for_task(model_key: str, label: str) -> Path | None:
    manifest_path = INITIAL_QUEUE / "manifest.json"
    terminal_markers = ("COMPLETED.txt", "PARTIAL.txt", "FAILED.txt", "CANCELLED.txt")
    while not manifest_path.is_file() or not any((INITIAL_QUEUE / marker).is_file() for marker in terminal_markers):
        time.sleep(SLEEP_SECONDS)
    manifest = read_json(manifest_path)
    rows = [row for row in manifest.get("tasks", []) if row.get("model_key") == model_key]
    if not rows:
        task_keys = {
            "qwen3_8_27b_anchor_ifeval": "qwen3_8_27b_anchor_ifeval",
            "llama31_8b_spcr_e15": "llama31_8b_spcr_e15_ifeval",
        }
        task_key = task_keys.get(model_key)
        if task_key:
            rows = [row for row in manifest.get("tasks", []) if row.get("task_key") == task_key]
    if len(rows) != 1:
        raise RuntimeError(f"expected one initial IFEval task {model_key}, found {len(rows)}")
    row = rows[0]
    output = Path(row["output"]) if row.get("output") else None
    if row.get("status") in {"complete", "reused_completed"} and output is not None:
        note(f"reusing completed initial IFEval for {label}: {output}")
        return output
    status_path = Path(row["status_path"]) if row.get("status_path") else None
    if status_path is not None and status_path.is_file():
        task_status = read_json(status_path)
        if task_status.get("status") == "complete" and task_status.get("ifeval_result"):
            result = Path(task_status["ifeval_result"])
            output_dir = result.parent if result.is_file() else result
            if (output_dir / "COMPLETED.txt").is_file():
                note(f"reusing completed combined-chain IFEval for {label}: {output_dir}")
                return output_dir
    note(f"initial IFEval did not complete for {label}; status={row.get('status')}; output={output}")
    return None


def initial_spcr_output_for_task(task_key: str) -> tuple[Path, dict] | None:
    manifest_path = INITIAL_QUEUE / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = read_json(manifest_path)
    rows = [row for row in manifest.get("tasks", []) if row.get("task_key") == task_key]
    if len(rows) != 1 or rows[0].get("status") != "complete" or not rows[0].get("status_path"):
        return None
    status_path = Path(rows[0]["status_path"])
    if not status_path.is_file():
        return None
    task_status = read_json(status_path)
    if task_status.get("status") != "complete" or not task_status.get("spcr_output"):
        return None
    output = Path(task_status["spcr_output"])
    summary_path = output / "quality/result_summary.json"
    final_model = output / "quality/quality/final/model"
    if not (output / "COMPLETED.txt").is_file() or not summary_path.is_file():
        return None
    summary = read_json(summary_path)
    if summary.get("status") != "complete" or not summary.get("accepted_blocks"):
        return None
    if not (final_model / "config.json").is_file():
        return None
    return output, task_status


def initial_spcr_task_failed(task_key: str) -> bool:
    manifest_path = INITIAL_QUEUE / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = read_json(manifest_path)
    rows = [row for row in manifest.get("tasks", []) if row.get("task_key") == task_key]
    return len(rows) == 1 and rows[0].get("status") in {"failed", "cancelled"}


def find_qwen27_reload_diagnostic() -> tuple[Path, dict] | None:
    matches = sorted(
        RESULTS.glob("qwen3_8_27b_spcr_reload_diagnostic_*/preflight/preflight.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for result_path in matches:
        try:
            result = read_json(result_path)
            output = result_path.parent.parent
            if result.get("status") == "diagnostic_complete" and (output / "COMPLETED.txt").is_file():
                return output, result
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def initial_deployment_result(task_key: str) -> Path | None:
    """Reuse any complete, receipt-backed deployment pair instead of rerunning it."""
    manifests = sorted(
        (RESULTS / "logs").glob("**/manifest.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for manifest_path in manifests:
        try:
            manifest = read_json(manifest_path)
            rows = [row for row in manifest.get("tasks", []) if isinstance(row, dict) and row.get("task_key") == task_key]
            if len(rows) != 1 or rows[0].get("status") != "complete" or not rows[0].get("status_path"):
                continue
            status_path = Path(rows[0]["status_path"])
            if not status_path.is_file():
                continue
            task_status = read_json(status_path)
            if task_status.get("status") != "complete" or not task_status.get("deployment_output"):
                continue
            output = Path(task_status["deployment_output"])
            if not (output / "COMPLETED.txt").is_file():
                continue
            result = read_json(output / "benchmark.json")
            models = result.get("models") or []
            pair_checks = result.get("pair_metadata_checks") or []
            run_config = result.get("run_config") or {}
            expected_group = {
                "llama31_8b_deployment_pair": "table3_llama31_8b",
                "qwen3_32b_deployment_pair": "table3_qwen3_32b",
            }.get(task_key)
            if (
                result.get("status") == "complete"
                and len(models) == 2
                and all(model.get("status") == "complete" for model in models)
                and pair_checks
                and all(not item.get("mismatched_fields") for item in pair_checks)
                and (expected_group is None or all(item.get("comparison_group") == expected_group for item in pair_checks))
                and run_config.get("loader") == "transformers"
                and run_config.get("dtype") == "bfloat16"
                and run_config.get("batch_sizes") == "1,4"
                and run_config.get("context_lengths") == "512,2048"
                and int(run_config.get("output_tokens", 0)) == 128
                and int(run_config.get("warmup_iters", 0)) == 10
                and int(run_config.get("measure_iters", 0)) == 30
            ):
                return output
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def gpu_snapshot() -> tuple[dict[int, tuple[str, int]], set[int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    by_index = {
        int(index.strip()): (uuid.strip(), int(free.strip()))
        for index, uuid, free in (line.split(",") for line in rows.splitlines())
    }
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    busy_uuids = {line.strip() for line in apps.splitlines() if line.strip()}
    busy_ids = {index for index, (uuid, _free) in by_index.items() if uuid in busy_uuids}
    return by_index, busy_ids


def wait_gpu(gpu: int, label: str, min_free_mib: int = 64 * 1024) -> None:
    if gpu not in ALLOWED_GPUS:
        raise ValueError(f"GPU {gpu} is outside the visible server-28 GPU set")
    note(f"waiting for GPU {gpu} to be idle before {label}")
    while True:
        with gpu_reservation_lock:
            by_index, busy_ids = gpu_snapshot()
            occupied = busy_ids | reserved_gpu_ids
            target = by_index.get(gpu)
            if (
                target is not None
                and target[1] >= min_free_mib
                and gpu not in occupied
                and len(occupied) < MAX_ACTIVE_GPU_CARDS
            ):
                reserved_gpu_ids.add(gpu)
                return
        time.sleep(SLEEP_SECONDS)


def run_job(
    name: str,
    gpu: int,
    command: list[str],
    output: Path,
    log_path: Path,
    min_free_mib: int = 64 * 1024,
) -> bool:
    wait_gpu(gpu, name, min_free_mib)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        note(f"launching {name} on GPU {gpu}: {' '.join(command)}")
        with log_path.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(
                command,
                cwd=RUNTIME,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            mark(name, "running", gpu=gpu, pid=proc.pid, output=str(output), log=str(log_path))
            while proc.poll() is None:
                time.sleep(SLEEP_SECONDS)
        ok = proc.returncode == 0 and (output / "COMPLETED.txt").is_file()
        mark(
            name,
            "complete" if ok else "failed",
            gpu=gpu,
            pid=proc.pid,
            returncode=proc.returncode,
            output=str(output),
            log=str(log_path),
        )
        return ok
    finally:
        with gpu_reservation_lock:
            reserved_gpu_ids.discard(gpu)


def eval_output(model_key: str, gpu: int, when: str) -> Path:
    if model_key == "llama31_8b_spcr_e15":
        return RESULTS / f"llama31_8b_ifeval_parallel_{when}"
    return RESULTS / f"{model_key}_gpu{gpu}_after_{when}"


def run_ifeval(gpu: int, model_key: str, condition: str, checkpoint: Path) -> bool:
    when = stamp()
    output = eval_output(model_key, gpu, when)
    command = [
        "bash", str(RUN_IFEVAL), str(gpu), model_key, condition,
        str(checkpoint), str(output), "64GiB",
    ]
    return run_job(
        model_key, gpu, command, output,
        FOLLOWUP_QUEUE / f"{model_key}_{when}.launcher.log",
    )


def launch_qwen27_spcr_watchers(anchor_queue: Path, stamp_value: str) -> tuple[Path, Path]:
    preflight_queue = RESULTS / "logs" / f"qwen3_8_27b_spcr_preflight_gpu28_{stamp_value}"
    spcr_queue = RESULTS / "logs" / f"qwen3_8_27b_spcr_e13_gpu28_{stamp_value}"
    env = os.environ.copy()
    env.update({
        "QWEN27_ANCHOR_QUEUE": str(anchor_queue),
        "QWEN27_PREFLIGHT_QUEUE": str(preflight_queue),
        "QWEN27_SPCR_QUEUE": str(spcr_queue),
    })
    anchor = Path((QWEN27_ROOT / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    reusable_preflight = None
    candidates = (path for path in RESULTS.glob("qwen3_8_27b_spcr_adapter_preflight_*") if path.is_dir())
    for candidate in sorted(candidates, key=lambda path: path.stat().st_mtime, reverse=True):
        marker = candidate / "COMPLETED.txt"
        result = candidate / "preflight" / "preflight.json"
        if not marker.is_file() or not result.is_file():
            continue
        try:
            payload = read_json(result)
            config = payload.get("config", {})
            same_anchor = Path(config.get("anchor", "")).resolve() == anchor.resolve()
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if payload.get("status") == "passed" and same_anchor:
            reusable_preflight = candidate
            break

    watcher_jobs = [("qwen27_spcr_watcher", QWEN27_SPCR_DISPATCH)]
    if reusable_preflight is not None:
        preflight_queue.mkdir(parents=True, exist_ok=True)
        (preflight_queue / "DISPATCHED.txt").write_text(
            f"status=dispatched\noutput={reusable_preflight}\nanchor={anchor}\n"
            f"reused_completed_preflight=true\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        (preflight_queue / "COMPLETED.txt").write_text(
            f"status=complete\noutput={reusable_preflight}\nreused_completed_preflight=true\n",
            encoding="utf-8",
        )
        mark("qwen27_adapter_preflight", "complete", output=str(reusable_preflight), reused_complete=True)
    else:
        watcher_jobs.insert(0, ("qwen27_preflight_watcher", QWEN27_ADAPTER_DISPATCH))

    for label, script in watcher_jobs:
        log_path = FOLLOWUP_QUEUE / f"{label}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as stream:
            proc = subprocess.Popen(
                ["bash", str(script)], env=env, cwd=PROJECT,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        mark(label, "watching", pid=proc.pid, queue=str(preflight_queue if "preflight" in label else spcr_queue))
    return preflight_queue, spcr_queue


def wait_spcr_output(spcr_queue: Path) -> Path | None:
    note(f"waiting for Qwen27 SPCR dispatch: {spcr_queue}")
    while not any((spcr_queue / name).is_file() for name in ("DISPATCHED.txt", "SKIPPED.txt", "FAILED.txt")):
        time.sleep(SLEEP_SECONDS)
    if (spcr_queue / "SKIPPED.txt").is_file() or (spcr_queue / "FAILED.txt").is_file():
        mark("qwen27_spcr", "not_dispatched", queue=str(spcr_queue))
        return None
    receipt = {}
    for line in (spcr_queue / "DISPATCHED.txt").read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            receipt[key] = value
    output = Path(receipt.get("output", ""))
    if not str(output) or output == Path("."):
        mark("qwen27_spcr", "invalid_dispatch_receipt", queue=str(spcr_queue))
        return None
    wait_output(output, "Qwen27 SPCR pipeline")
    return output


def make_pair_specs(
    model: str,
    group: str,
    anchor: Path,
    spcr: Path,
    summary_path: Path,
    expected_accepted: list[int] | None = None,
    expected_bits: float | None = None,
) -> list[dict[str, Any]]:
    summary = read_json(summary_path) if summary_path.is_file() else None
    if summary is not None and summary.get("status") != "complete":
        raise RuntimeError(f"{model} SPCR quality summary is not complete: {summary.get('status')}")
    if summary is None and (expected_accepted is None or expected_bits is None):
        raise FileNotFoundError(f"{model} SPCR quality summary is missing: {summary_path}")
    accepted = (
        sorted(int(value) for value in summary.get("accepted_blocks", []))
        if summary is not None else sorted(expected_accepted or [])
    )
    if not accepted:
        raise RuntimeError(f"{model} SPCR has no accepted blocks")
    if expected_accepted is not None and accepted != sorted(expected_accepted):
        raise RuntimeError(f"{model} accepted-block mismatch: {accepted}")
    bits = (summary.get("effective_average_bits") or summary.get("effective_bits")) if summary is not None else expected_bits
    if bits is None:
        for path in (spcr / "effective_bitwidth.json", spcr.parent / "effective_bitwidth.json", summary_path.parent / "effective_bitwidth.json"):
            if path.is_file():
                record = read_json(path)
                bits = (record.get("packed_checkpoint") or {}).get("effective_average_bits") or record.get("effective_average_bits")
                if bits is not None:
                    break
    if bits is None:
        raise RuntimeError(f"{model} effective packed bitwidth is missing")
    bits = float(bits)
    if expected_bits is not None and abs(bits - expected_bits) > 0.02:
        raise RuntimeError(f"{model} effective-bitwidth mismatch: {bits}")
    for path in (anchor / "config.json", spcr / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    return [
        {
            "label": f"{model} AutoRound W3A16/G128 anchor",
            "model": model,
            "method": "AutoRound anchor",
            "path": str(anchor),
            "accepted_blocks": [],
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": bits,
        },
        {
            "label": f"{model} fused SPCR checkpoint",
            "model": model,
            "method": "fused SPCR",
            "path": str(spcr),
            "accepted_blocks": accepted,
            "representation": "packed",
            "comparison_group": group,
            "effective_bitwidth": bits,
        },
    ]


def completed_table3_pair(group: str, specs: list[dict[str, Any]]) -> Path | None:
    """Find a finished deployment pair for these exact checkpoints and settings."""
    candidates = sorted(
        RESULTS.glob(f"table3_{group}_*/benchmark.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for benchmark_path in candidates:
        output = benchmark_path.parent
        completion = output / "COMPLETED.txt"
        receipt_path = output / "report_receipt.json"
        if not completion.is_file() or not receipt_path.is_file():
            continue
        try:
            payload = read_json(benchmark_path)
            config = payload.get("run_config") or {}
            spec_path = Path(config.get("model_specs", ""))
            receipt = read_json(receipt_path)
            if (
                payload.get("status") != "complete"
                or "status=complete" not in completion.read_text(encoding="utf-8").splitlines()
                or receipt.get("status") != "complete"
                or not spec_path.is_file()
                or read_json(spec_path) != specs
                or payload.get("model_specs_sha256") != hashlib.sha256(spec_path.read_bytes()).hexdigest()
                or [item.get("spec") for item in payload.get("models", [])] != specs
            ):
                continue
            report = Path(receipt.get("report", ""))
            if not report.is_file() or report.stat().st_size == 0:
                continue
            return output
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def run_table3_pair(gpu: int, model: str, group: str, specs: list[dict[str, Any]]) -> bool:
    existing = completed_table3_pair(group, specs)
    if existing is not None:
        note(f"reusing completed Table 3 pair for {model}: {existing}")
        return True
    when = stamp()
    label = f"table3_{group}_{when}"
    spec_path = FOLLOWUP_QUEUE / f"{group}_{when}_model_specs.json"
    output = RESULTS / label
    output.mkdir(parents=True, exist_ok=False)
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    command = ["bash", str(TABLE3_RUNNER), str(gpu), label, str(spec_path), str(output)]
    return run_job(
        f"{model}_deployment_pair", gpu, command, output,
        FOLLOWUP_QUEUE / f"{label}.launcher.log", min_free_mib=40 * 1024,
    )


def publish_qwen27_anchor_receipt(anchor_queue: Path) -> None:
    checkpoint = Path((QWEN27_ROOT / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    if not (QWEN27_ROOT / "COMPLETED.txt").is_file() or not (checkpoint / "config.json").is_file():
        raise RuntimeError("Qwen27 anchor six-task result or checkpoint completion receipt is missing")
    anchor_queue.mkdir(parents=True, exist_ok=True)
    (anchor_queue / "DISPATCHED.txt").write_text(
        f"status=dispatched\noutput={QWEN27_ROOT}\ncheckpoint={checkpoint}\n"
        f"reused_completed_anchor=true\ncompleted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    (anchor_queue / "COMPLETED.txt").write_text(
        f"status=complete\noutput={QWEN27_ROOT}\ncheckpoint={checkpoint}\n",
        encoding="utf-8",
    )


def qwen27_lane() -> None:
    gpu = 5
    try:
        old_output = initial_result_for_task("qwen3_8_27b_anchor_ifeval", "Qwen3.8-27B AutoRound IFEval")
        checkpoint = Path((QWEN27_ROOT / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
        qwen27_ifeval_ok = old_output is not None and wait_output(old_output, "completed Qwen3.8-27B AutoRound IFEval")
        if qwen27_ifeval_ok:
            mark("qwen3_8_27b_anchor_ifeval", "complete", output=str(old_output), reused_initial_result=True)
        else:
            qwen27_ifeval_ok = run_ifeval(
                gpu, "qwen3_8_27b_anchor_ifeval", "Qwen3.8-27B AutoRound完整量化锚点", checkpoint
            )
            if not qwen27_ifeval_ok:
                note("Qwen27 AutoRound IFEval did not complete; continue with the independent six-task resume")
        canonical_accuracy = QWEN27_ROOT / "six_tasks_full.json"
        if complete_accuracy(canonical_accuracy, TASKS_6):
            mark(
                "qwen3_8_27b_autoround_six_tasks", "complete",
                output=str(canonical_accuracy), reused_complete=True,
            )
            ok = True
        else:
            qwen27_stamp = stamp()
            ok = run_job(
                "qwen3_8_27b_autoround_six_tasks",
                gpu,
                [str(PYTHON), str(QWEN27_RESUME), "--gpu", str(gpu), "--stamp", qwen27_stamp],
                QWEN27_ROOT,
                FOLLOWUP_QUEUE / f"qwen3_8_27b_autoround_six_tasks_{qwen27_stamp}.log",
            )
        if not ok:
            mark("qwen27_spcr", "skipped", reason="AutoRound anchor accuracy did not complete")
            mark("qwen27_lane", "skipped", reason="AutoRound anchor accuracy did not complete")
            return

        initial_spcr = initial_spcr_output_for_task("qwen3_8_27b_spcr_pipeline")
        if initial_spcr is not None:
            spcr_output, initial_spcr_status = initial_spcr
            preflight_queue = Path(initial_spcr_status.get("preflight_output", ""))
            spcr_queue = INITIAL_QUEUE
            mark(
                "qwen27_spcr", "complete", output=str(spcr_output),
                reused_initial_result=True, quality_summary=initial_spcr_status.get("quality_summary"),
            )
        elif initial_spcr_task_failed("qwen3_8_27b_spcr_pipeline"):
            prior_diagnostic = find_qwen27_reload_diagnostic()
            if prior_diagnostic is None:
                diagnostic_stamp = stamp()
                diagnostic_output = RESULTS / f"qwen3_8_27b_spcr_reload_diagnostic_{diagnostic_stamp}"
                diagnostic_ok = run_job(
                    "qwen3_8_27b_spcr_reload_diagnostic",
                    gpu,
                    [
                        "bash", str(QWEN27_RELOAD_DIAGNOSTIC), str(gpu), diagnostic_stamp, str(checkpoint),
                    ],
                    diagnostic_output,
                    FOLLOWUP_QUEUE / f"qwen3_8_27b_spcr_reload_diagnostic_{diagnostic_stamp}.launcher.log",
                )
                diagnostic_result_path = diagnostic_output / "preflight/preflight.json"
                diagnostic_result = read_json(diagnostic_result_path) if diagnostic_result_path.is_file() else {}
            else:
                diagnostic_output, diagnostic_result = prior_diagnostic
                diagnostic_ok = True
            mark(
                "qwen3_8_27b_spcr_reload_diagnostic",
                "complete" if diagnostic_ok else "failed",
                output=str(diagnostic_output),
                production_gate_passed=diagnostic_result.get("production_gate_passed"),
                whole_packed_export_reload=diagnostic_result.get("checks", {}).get("whole_packed_export_reload"),
                packed_weight_roundtrip=diagnostic_result.get("checks", {}).get("packed_weight_roundtrip"),
            )
            mark(
                "qwen27_spcr", "failed",
                reason="The initial Qwen27 adapter preflight/pipeline task failed; modulewise export/reload diagnosis was run, and no duplicate SPCR chain was launched.",
                diagnostic_output=str(diagnostic_output),
                diagnostic_complete=diagnostic_ok,
                production_gate_passed=diagnostic_result.get("production_gate_passed"),
            )
            mark(
                "qwen27_lane", "partial",
                reason="Qwen27 SPCR remains blocked until the unchanged export/reload gate passes.",
                diagnostic_output=str(diagnostic_output),
            )
            return
        else:
            chain_stamp = stamp()
            anchor_queue = RESULTS / "logs" / f"qwen3_8_27b_anchor_complete_gpu28_{chain_stamp}"
            publish_qwen27_anchor_receipt(anchor_queue)
            preflight_queue, spcr_queue = launch_qwen27_spcr_watchers(anchor_queue, chain_stamp)
            spcr_output = wait_spcr_output(spcr_queue)
        if spcr_output is None:
            mark("qwen27_lane", "skipped", reason="Qwen27 SPCR did not produce a dispatched output")
            return
        summary_path = spcr_output / "quality/result_summary.json"
        if not summary_path.is_file():
            mark("qwen27_spcr", "missing_quality_summary", output=str(spcr_output))
            return
        summary = read_json(summary_path)
        accepted = summary.get("accepted_blocks", [])
        final_model = spcr_output / "quality/quality/final/model"
        if summary.get("status") != "complete" or not accepted or not (final_model / "config.json").is_file():
            mark("qwen27_spcr", "no_complete_accepted_checkpoint", output=str(spcr_output), quality_status=summary.get("status"))
            mark(
                "qwen27_lane", "skipped",
                reason="Qwen27 SPCR did not produce a complete accepted checkpoint",
                output=str(spcr_output), quality_status=summary.get("status"),
            )
            return
        spcr_accuracy_stamp = stamp()
        spcr_accuracy_root = RESULTS / f"qwen3_8_27b_spcr_six_tasks_gpu{gpu}_{spcr_accuracy_stamp}"
        spcr_accuracy_ok = run_job(
            "qwen3_8_27b_spcr_six_task_accuracy",
            gpu,
            [
                str(PYTHON), "-u", str(QWEN27_SPCR_ACCURACY_RUNNER),
                "--gpu", str(gpu), "--checkpoint", str(final_model),
                "--quality-summary", str(summary_path), "--stamp", spcr_accuracy_stamp,
            ],
            spcr_accuracy_root,
            FOLLOWUP_QUEUE / f"qwen3_8_27b_spcr_six_tasks_{spcr_accuracy_stamp}.launcher.log",
        )
        if not spcr_accuracy_ok:
            note("Qwen27 SPCR six-task accuracy did not complete; retain other independent follow-ups")
        spcr_ifeval_ok = run_ifeval(
            gpu, "qwen3_8_27b_spcr_ifeval", "Qwen3.8-27B 完整SPCR模型", final_model
        )
        if not spcr_ifeval_ok:
            note("Qwen27 SPCR IFEval did not complete")
        specs = make_pair_specs(
            "Qwen3.8-27B", "table3_qwen3_8_27b", checkpoint, final_model,
            summary_path, expected_bits=4.375985,
        )
        pair_ok = run_table3_pair(gpu, "Qwen3.8-27B", "table3_qwen3_8_27b", specs)
        lane_ok = qwen27_ifeval_ok and spcr_accuracy_ok and spcr_ifeval_ok and pair_ok
        mark(
            "qwen27_lane", "complete" if lane_ok else "partial",
            anchor_queue=str(anchor_queue), preflight_queue=str(preflight_queue),
            spcr_queue=str(spcr_queue), spcr_output=str(spcr_output),
            anchor_ifeval_complete=qwen27_ifeval_ok,
            spcr_six_task_accuracy_complete=spcr_accuracy_ok,
            spcr_ifeval_complete=spcr_ifeval_ok, deployment_pair_complete=pair_ok,
            spcr_six_task_result=str(spcr_accuracy_root / "six_tasks_full.json"),
        )
    except Exception as exc:
        mark("qwen27_lane", "failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        qwen27_done.set()


def llama31_ifeval_lane() -> None:
    try:
        mark(
            "llama31_8b_spcr_e15", "skipped",
            reason="Table 1(d) anchor and SPCR IFEval cells are already filled in document revision 1220",
        )
    except Exception as exc:
        mark("llama31_8b_spcr_ifeval", "failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        llama31_ifeval_done.set()


def qwen32_accuracy_lane() -> None:
    gpu = 6
    try:
        llama31_ifeval_done.wait()
        canonical = QWEN32_OUT / "quality/quality/final/six_tasks_full_lm_eval_0_4_4.json"
        if canonical.is_file():
            prior = read_json(canonical)
            if prior.get("complete") is True and int(prior.get("completed_tasks", 0)) == 6:
                mark("qwen3_32b_spcr_six_task_accuracy", "complete", output=str(canonical), reused_complete=True)
                return
        when = stamp()
        output = QWEN32_OUT / f"quality/quality/final/six_task_resume_{when}"
        ok = run_job(
            "qwen3_32b_spcr_six_task_accuracy",
            gpu,
            [str(PYTHON), str(QWEN32_ACCURACY_RESUME), "--gpu", str(gpu), "--stamp", when],
            output,
            FOLLOWUP_QUEUE / f"qwen3_32b_spcr_six_task_resume_{when}.log",
        )
        if ok:
            mark(
                "qwen3_32b_spcr_six_task_accuracy", "complete",
                output=str(canonical), resumed_run=str(output), gpu=gpu,
            )
        else:
            mark("qwen3_32b_spcr_six_task_accuracy", "failed", output=str(output), gpu=gpu)
    except Exception as exc:
        mark("qwen3_32b_spcr_six_task_accuracy", "failed", error=f"{type(exc).__name__}: {exc}")

def llama31_deployment_pair_lane() -> None:
    gpu = 7
    try:
        previous = initial_deployment_result("llama31_8b_deployment_pair")
        if previous is not None:
            mark("llama31_8b_deployment_pair", "complete", output=str(previous), reused_initial_result=True)
            return
        llama_anchor = PROJECT / "code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
        llama_spcr = PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"
        llama_summary = PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/result_summary.json"
        specs = make_pair_specs(
            "Llama3.1-8B-Instruct", "table3_llama31_8b", llama_anchor, llama_spcr,
            llama_summary, expected_accepted=[6], expected_bits=4.8304,
        )
        ok = run_table3_pair(gpu, "Llama3.1-8B-Instruct", "table3_llama31_8b", specs)
        mark("llama31_8b_deployment_pair", "complete" if ok else "failed")
    except Exception as exc:
        mark("llama31_8b_deployment_pair", "failed", error=f"{type(exc).__name__}: {exc}")

def llama2_deployment_pair_lane() -> None:
    try:
        mark(
            "llama2_7b_deployment_pair", "skipped",
            reason="Table 3 Llama2-7B anchor/SPCR values are already filled in document revision 1220",
        )
    except Exception as exc:
        mark("llama2_7b_deployment_pair", "failed", error=f"{type(exc).__name__}: {exc}")


def qwen32_deployment_lane() -> None:
    try:
        previous = initial_deployment_result("qwen3_32b_deployment_pair")
        if previous is not None:
            mark("qwen32_deployment_pair", "complete", output=str(previous), reused_initial_result=True)
            return
        # This frozen Qwen32 anchor/SPCR pair is independent of the Qwen27
        # repair lane. Let it use GPU 0 while Qwen27 waits for four idle cards;
        # run_job and the Qwen27 watcher both check active GPU processes.
        summary_path = QWEN32_OUT / "quality/result_summary.json"
        anchor = PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
        spcr = QWEN32_OUT / "quality/quality/final/model"
        source_summary_path = QWEN32_OUT / "run/result_summary.json"
        selection_path = QWEN32_OUT / "quality/quality/cirs_selection/qwen3_32b_spcr_e13_b035g060_20261024-032418_selection.json"
        composition_path = QWEN32_OUT / "quality/quality/final/composition_manifest.json"
        bitwidth_path = QWEN32_OUT / "quality/quality/final/effective_bitwidth.json"
        for path in (anchor / "config.json", spcr / "config.json", source_summary_path, selection_path, composition_path, bitwidth_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        source_summary = read_json(source_summary_path)
        selection = read_json(selection_path)
        composition = read_json(composition_path)
        bitwidth = read_json(bitwidth_path)
        expected_blocks = [13, 33, 34]
        if (
            source_summary.get("status") != "certificate_ready"
            or sorted(source_summary.get("accepted_blocks", [])) != expected_blocks
            or sorted(selection.get("accepted_blocks", [])) != expected_blocks
            or sorted(composition.get("accepted_blocks", [])) != expected_blocks
        ):
            raise RuntimeError("Qwen32 SPCR selection/composition evidence disagrees with the frozen accepted blocks")
        effective_bits = float((bitwidth.get("packed_checkpoint") or bitwidth.get("algorithmic"))[
            "effective_average_bits"
        ])
        specs = make_pair_specs(
            "Qwen3-32B", "table3_qwen3_32b", anchor, spcr,
            summary_path, expected_accepted=expected_blocks, expected_bits=effective_bits,
        )
        ok = run_table3_pair(0, "Qwen3-32B", "table3_qwen3_32b", specs)
        mark("qwen32_deployment_pair", "complete" if ok else "failed")
    except Exception as exc:
        mark("qwen32_deployment_pair", "failed", error=f"{type(exc).__name__}: {exc}")


def llama70_deployment_lane() -> None:
    try:
        anchor_output = wait_dispatch_output(LLAMA70_ANCHOR_QUEUE, "llama70 AutoRound anchor")
        if anchor_output is None:
            return
        spcr_output = wait_dispatch_output(LLAMA70_SPCR_QUEUE, "llama70 SPCR")
        if spcr_output is None:
            return
        anchor = Path((anchor_output / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
        spcr = spcr_output / "quality/quality/final/model"
        summary_path = spcr_output / "quality/result_summary.json"
        specs = make_pair_specs(
            "Llama3.1-70B-Instruct", "table3_llama31_70b", anchor, spcr, summary_path,
        )
        # Keep the single-GPU deployment probe outside the four-card IFEval lane,
        # whose scheduler now excludes GPUs with an active compute process.
        ok = run_table3_pair(4, "Llama3.1-70B-Instruct", "table3_llama31_70b", specs)
        mark("llama70_deployment_pair", "complete" if ok else "failed", output=str(spcr_output))
    except Exception as exc:
        mark("llama70_deployment_pair", "failed", error=f"{type(exc).__name__}: {exc}")


def main() -> None:
    FOLLOWUP_QUEUE.mkdir(parents=True, exist_ok=True)
    save_state()
    threads = [
        threading.Thread(target=qwen27_lane, name="qwen27-followups"),
        threading.Thread(target=llama31_ifeval_lane, name="llama31-ifeval"),
        threading.Thread(target=llama31_deployment_pair_lane, name="llama31-deployment"),
        threading.Thread(target=llama2_deployment_pair_lane, name="llama2-deployment"),
        threading.Thread(target=qwen32_deployment_lane, name="qwen32-deployment"),
        threading.Thread(target=qwen32_accuracy_lane, name="qwen32-accuracy"),
        threading.Thread(target=llama70_deployment_lane, name="llama70-deployment"),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with state_lock:
        states = [item.get("status") for item in state["tasks"].values()]
        state["status"] = "complete" if states and all(value in {"complete", "skipped"} for value in states) else "partial"
        state["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_state()
    (FOLLOWUP_QUEUE / ("COMPLETED.txt" if state["status"] == "complete" else "PARTIAL.txt")).write_text(
        f"status={state['status']}\ncompleted_at={state['completed_at']}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        FOLLOWUP_QUEUE.mkdir(parents=True, exist_ok=True)
        note(f"dispatcher failed: {type(exc).__name__}: {exc}")
        (FOLLOWUP_QUEUE / "FAILED.txt").write_text(
            f"status=failed\nerror={type(exc).__name__}: {exc}\nfailed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        raise
