#!/usr/bin/env python3
"""Fill freed GPU slots with missing Qwen3-8B/14B IFEval table cells."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOG_ROOT = RESULTS / "logs/qwen3_8b_14b_ifeval_gapfill_gpu28_20261025"
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"

# GPU28 has eight A100s. The 4-GPU Qwen3-32B runs share devices with the
# single-GPU IFEval jobs. Permit the two queued Qwen3-14B rows to use additional
# high-memory shards when the snapshot shows enough free VRAM, while keeping a
# hard cap on total experiment roots.
MAX_PROGRAMS = 12
MIN_FREE_MIB = 45056
POLL_SECONDS = 30

QWEN32_QUEUE = PROJECT / "code/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_e13_remaining_after_canary_20261023.tsv"
QWEN32_DISPATCH = RESULTS / "logs/qwen3_32b_spcr_e13_remaining_wave4_20261023"

QWEN8_SOURCE = Path("/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218")
QWEN8_ANCHOR = PROJECT / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
QWEN8_SPCR = RESULTS / "qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model"
QWEN14_SOURCE = Path("/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18")
QWEN14_ANCHOR = PROJECT / "code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
QWEN14_SPCR = PROJECT / "code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"


@dataclass(frozen=True)
class Task:
    model_key: str
    condition: str
    checkpoint: Path


TASKS = [
    Task("qwen3_8b_source_ifeval", "Qwen3-8B 浮点源模型", QWEN8_SOURCE),
    Task("qwen3_8b_anchor_ifeval", "Qwen3-8B AutoRound 完整量化锚点", QWEN8_ANCHOR),
    Task("qwen3_8b_spcr_ifeval", "Qwen3-8B 完整 SPCR 模型", QWEN8_SPCR),
    Task("qwen3_14b_source_ifeval", "Qwen3-14B 浮点源模型", QWEN14_SOURCE),
    Task("qwen3_14b_anchor_ifeval", "Qwen3-14B AutoRound 完整量化锚点", QWEN14_ANCHOR),
    Task("qwen3_14b_spcr_ifeval", "Qwen3-14B 完整 SPCR 模型", QWEN14_SPCR),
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


def pid_alive(pid: int) -> bool:
    try:
        state = subprocess.check_output(["ps", "-p", str(pid), "-o", "stat="], text=True).strip()
    except subprocess.CalledProcessError:
        return False
    return bool(state) and not state.startswith("Z")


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


def complete_result(output: Path, task: Task) -> bool:
    if not (output / "COMPLETED.txt").is_file():
        return False
    try:
        result = json.loads((output / f"{task.model_key}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return result.get("complete") is True


def find_prior_complete(task: Task) -> Path | None:
    candidates = sorted(RESULTS.glob(f"{task.model_key}_*"), key=lambda path: path.stat().st_mtime, reverse=True)
    return next((path for path in candidates if complete_result(path, task)), None)


def gpu_snapshot() -> dict[int, tuple[int, int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus: dict[int, tuple[int, int]] = {}
    for row in rows.splitlines():
        index, uuid, free_mib, utilization, used_mib = (part.strip() for part in row.split(","))
        if index.isdigit() and free_mib.isdigit() and utilization.isdigit() and used_mib.isdigit():
            gpu = int(index)
            gpus[gpu] = (int(free_mib), int(utilization))
    return gpus


def qwen32_queue_pending() -> bool:
    if (QWEN32_DISPATCH / "ALL_COMPLETED.txt").is_file() or not QWEN32_QUEUE.is_file():
        return False
    watcher_pid = read_kv(QWEN32_DISPATCH / "watcher.pid").get("pid")
    if not watcher_pid:
        try:
            watcher_pid = (QWEN32_DISPATCH / "watcher.pid").read_text(encoding="utf-8").strip()
        except OSError:
            return False
    try:
        if not pid_alive(int(watcher_pid)):
            return False
    except ValueError:
        return False

    entries = []
    for line in QWEN32_QUEUE.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) == 3 and fields[2].strip():
            entries.append(fields[2].strip())
    if any(not (QWEN32_DISPATCH / f"{suffix}.launched").is_file() for suffix in entries):
        return True

    for marker in QWEN32_DISPATCH.glob("*.launched"):
        runner_pid = read_kv(marker).get("runner_pid")
        try:
            if runner_pid and pid_alive(int(runner_pid)):
                return True
        except ValueError:
            continue
    return False


def free_qwen32_gpus() -> int:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"], text=True,
    )
    gpu_state: dict[str, int] = {}
    for row in rows.splitlines():
        uuid, used_mib = (part.strip() for part in row.split(","))
        if used_mib.isdigit():
            gpu_state[uuid] = int(used_mib)
    app_rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True,
        stderr=subprocess.DEVNULL,
    )
    active_uuids = {row.strip() for row in app_rows.splitlines() if row.strip() and not row.startswith("No running")}
    return sum(1 for uuid, used in gpu_state.items() if uuid not in active_uuids and used <= 2048)


def gpu_candidates(reserved: set[int]) -> list[tuple[int, int, int]]:
    gpus = gpu_snapshot()
    candidates = [
        (utilization, -free_mib, gpu)
        for gpu, (free_mib, utilization) in gpus.items()
        if gpu not in reserved and free_mib >= MIN_FREE_MIB
    ]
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
            pid, gpu, output = 0, -1, Path()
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
                    f"status=failed\nreason=runner_exited_without_terminal_receipt\npid={pid}\n"
                    f"failed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                failed[model_key] = str(output)
                note(f"IFEval row exited without terminal receipt: {model_key} pid={pid}")
                del active[model_key]

        reserved = {int(entry["gpu"]) for entry in active.values() if int(entry["gpu"]) >= 0}
        while pending and active_roots() < MAX_PROGRAMS:
            if qwen32_queue_pending() and free_qwen32_gpus() >= 4:
                note("holding single-GPU dispatch for the pending four-GPU Qwen3-32B queue")
                break
            candidates = gpu_candidates(reserved)
            if not candidates:
                break
            utilization, negative_free, gpu = candidates[0]
            task = pending.pop(0)
            if not (task.checkpoint / "config.json").is_file():
                failed[task.model_key] = f"checkpoint_missing:{task.checkpoint}"
                note(f"checkpoint missing for {task.model_key}: {task.checkpoint}")
                continue

            task_root = LOG_ROOT / task.model_key
            stamp = time.strftime("%Y%m%d-%H%M%S")
            output = RESULTS / f"{task.model_key}_gapfill_gpu28_{stamp}"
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
            note(
                f"dispatched {task.model_key} pid={proc.pid} gpu={gpu} util_before={utilization} "
                f"free_mib_before={-negative_free} output={output}"
            )

        manifest = [
            {
                "model_key": task.model_key,
                "condition": task.condition,
                "checkpoint": str(task.checkpoint),
                "status": "completed" if task.model_key in completed else "failed" if task.model_key in failed else "running" if task.model_key in active else "pending",
                "output": completed.get(task.model_key) or failed.get(task.model_key) or str(active.get(task.model_key, {}).get("output", "")),
                "gpu": active.get(task.model_key, {}).get("gpu"),
            }
            for task in TASKS
        ]
        (LOG_ROOT / "task_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if pending or active:
            time.sleep(POLL_SECONDS)

    status = "complete" if len(completed) == len(TASKS) and not failed else "partial"
    (LOG_ROOT / "COMPLETED.txt").write_text(
        f"status={status}\nexpected={len(TASKS)}\ncompleted={len(completed)}\nfailed={len(failed)}\n"
        f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
        encoding="utf-8",
    )
    note(f"Qwen3-8B/14B IFEval gap-fill queue terminal: {status}, completed={completed}, failed={failed}")


if __name__ == "__main__":
    main()
