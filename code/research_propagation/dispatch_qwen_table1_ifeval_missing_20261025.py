#!/usr/bin/env python3
"""Run the 15 missing Qwen Table-1 IFEval cells after the GPU queues drain."""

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
QUEUE = Path(os.environ.get(
    "QWEN_TABLE1_IFEVAL_QUEUE", str(LOGS / "qwen_table1_ifeval_missing_20261025")
))
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
ALLOWED_GPU_IDS = {0, 1, 2, 3, 4, 7}
MAX_ACTIVE_GPU_PROGRAMS = 6

QWEN32 = LOGS / "qwen3_32b_spcr_e13_remaining_wave4_20261023"
FINEGRID = LOGS / "llama2_7b_spcr_e13_finegrid_w52_w59_20261025-0130"
TABLE3 = LOGS / "table3_deployment_after_tableD_20261024"
TABLE3_REMAINING = LOGS / "table3_remaining_deployment_pairs_gpu28_20261024"
IFEVAL8 = LOGS / "llama31_8b_ifeval_after_table3_20261024"
QWEN27_ANCHOR = LOGS / "qwen3_8_27b_autoround_after_bf16_20261024"
QWEN27_SPCR = LOGS / "qwen3_8_27b_spcr_e13_after_preflight_20261024"
QWEN32_SOURCE = LOGS / "qwen3_32b_bf16_source_reference_after_spcr_20261024"
QWEN27_SOURCE = LOGS / "qwen3_8_27b_bf16_source_reference_after_qwen32_20261024"
LLAMA70_SOURCE = LOGS / "llama31_70b_instruct_bf16_source_reference_after_qwen27_20261024"

QWEN4_ANCHOR = RUNTIME / "code/research_propagation/results/unified_table_fill_20261021/anchors/qwen3_4b_w3a16g128_20261021-140823/checkpoint"
QWEN4_SPCR = RUNTIME / "code/research_propagation/results/unified_table_fill_20261021/quality/qwen3_4b_n16_nu1_g16_lambda0p25_qdq0p025_final_quality_20261021-1824/quality/final/model"
QWEN4_QUALITY = RUNTIME / "code/research_propagation/results/unified_table_fill_20261021/quality/qwen3_4b_n16_nu1_g16_lambda0p25_qdq0p025_final_quality_20261021-1824/result_summary.json"
QWEN8_ANCHOR = PROJECT / "code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
QWEN8_SPCR = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021/qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model"
QWEN14_ANCHOR = PROJECT / "code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
QWEN14_SPCR = PROJECT / "code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"
QWEN32_ANCHOR = PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
QWEN14_SPCR_TRANSFER = QWEN14_SPCR / "QWEN14_SPCR_TRANSFER_COMPLETE.txt"

BASE_MODELS = {
    "qwen3_4b": Path("/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen3_8b": Path("/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"),
    "qwen3_14b": None,
    "qwen3_32b": Path("/data01/home/zukang.xu/.cache/models/Qwen3-32B"),
    "qwen3_8_27b": Path("/data01/home/zukang.xu/.cache/models/Qwen3.8-27B"),
}
MODEL_LABELS = {
    "qwen3_4b": "Qwen3-4B",
    "qwen3_8b": "Qwen3-8B",
    "qwen3_14b": "Qwen3-14B",
    "qwen3_32b": "Qwen3-32B",
    "qwen3_8_27b": "Qwen3.8-27B",
}
CONDITION_LABELS = {
    "source": "浮点源模型",
    "anchor": "AutoRound完整量化锚点",
    "spcr": "完整SPCR模型",
}


@dataclass(frozen=True)
class Task:
    model_key: str
    condition: str
    checkpoint: Path
    gpu_count: int
    max_memory: str
    min_free_gib: int

    @property
    def name(self) -> str:
        return self.model_key

    @property
    def label(self) -> str:
        return f"{self.model_key}_{self.condition.lower()}"


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "watcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def wait_file(path: Path) -> None:
    while not path.is_file() or path.stat().st_size == 0:
        time.sleep(60)


def read_kv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            result[key] = value
    return result


def wait_terminal(output: Path) -> None:
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)


def wait_dispatched_queue(queue: Path) -> None:
    while not (queue / "DISPATCHED.txt").is_file() and not (queue / "SKIPPED.txt").is_file():
        time.sleep(60)
    if (queue / "SKIPPED.txt").is_file():
        note(f"upstream queue skipped: {queue.name}")
        return
    receipt = read_kv(queue / "DISPATCHED.txt")
    output = Path(receipt.get("output", ""))
    wait_terminal(output)
    note(f"upstream queue terminal: {queue.name}")


def wait_existing_queues() -> None:
    note("waiting for the existing deployment and fine-grid queues")
    wait_file(QWEN32 / "ALL_COMPLETED.txt")

    queue_log = FINEGRID / "queue.log"
    while not queue_log.is_file() or not any(
        line.startswith("all_dispatched=") for line in queue_log.read_text(encoding="utf-8").splitlines()
    ):
        time.sleep(60)
    while True:
        rows = [line for line in queue_log.read_text(encoding="utf-8").splitlines() if line.startswith("wave=")]
        labels = [line.split("label=", 1)[1].split(" ", 1)[0] for line in rows]
        if len(labels) >= 8:
            break
        time.sleep(60)
    for label in labels[:8]:
        wait_terminal(RESULTS / label)
        note(f"fine-grid task terminal: {label}")

    wait_file(TABLE3_REMAINING / "COMPLETED.txt")
    wait_file(IFEVAL8 / "COMPLETED.txt")
    for queue in (QWEN32_SOURCE, QWEN27_SOURCE, LLAMA70_SOURCE):
        wait_dispatched_queue(queue)
    wait_existing_table3()
    note("all predecessor experiment queues reached terminal states")


def wait_existing_table3() -> None:
    dispatch_log = TABLE3 / "dispatch.log"
    while not dispatch_log.is_file() or not any(
        line.startswith("llama_out=") for line in dispatch_log.read_text(encoding="utf-8").splitlines()
    ):
        time.sleep(60)
    paths = read_kv(dispatch_log)
    for key in ("qwen_out", "llama_out"):
        output = Path(paths[key])
        wait_terminal(output)


def resolve_checkpoint(queue: Path) -> Path | None:
    skipped = queue / "SKIPPED.txt"
    if skipped.is_file():
        note(f"checkpoint queue skipped: {queue.name}")
        return None
    while not (queue / "DISPATCHED.txt").is_file() and not skipped.is_file():
        time.sleep(60)
    if skipped.is_file():
        note(f"checkpoint queue skipped: {queue.name}")
        return None
    receipt = read_kv(queue / "DISPATCHED.txt")
    output = Path(receipt.get("output", ""))
    checkpoint_file = output / "checkpoint_path.txt"
    while not checkpoint_file.is_file() and not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(60)
    if not checkpoint_file.is_file():
        note(f"no anchor checkpoint available: {queue.name}")
        return None
    return Path(checkpoint_file.read_text(encoding="utf-8").strip())


def download_qwen14_source() -> Path:
    # Reuse the existing Hugging Face cache: it already contains complete and
    # resumable Qwen3-14B shards from prior runs, avoiding a second full copy.
    destination = Path("/data01/home/zukang.xu/.cache/huggingface/hub")
    while True:
        try:
            code = (
                "from huggingface_hub import snapshot_download; "
                f"print(snapshot_download(repo_id='Qwen/Qwen3-14B', cache_dir='{destination}'))"
            )
            output = subprocess.check_output([str(PYTHON), "-c", code], text=True, stderr=subprocess.STDOUT)
            path = Path(output.strip().splitlines()[-1])
            if (path / "config.json").is_file() and (path / "model.safetensors.index.json").is_file():
                note(f"Qwen3-14B source checkpoint ready: {path}")
                return path
            raise RuntimeError(f"snapshot lacks expected model files: {path}")
        except Exception as exc:  # keep the queue alive across transient network failures
            note(f"Qwen3-14B source download pending: {type(exc).__name__}: {exc}")
            time.sleep(300)


def resolve_qwen32_spcr() -> Path | None:
    paths = read_kv(TABLE3 / "dispatch.log")
    qwen_output = Path(paths["qwen_out"])
    specs_path = qwen_output / "model_specs.json"
    wait_file(specs_path)
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    for spec in specs:
        if spec.get("method") == "fused SPCR":
            return Path(spec["path"])
    note("Table-3 Qwen32 selection has no fused-SPCR model spec")
    return None


def resolve_checkpoints(qwen14_source: Path) -> dict[str, dict[str, Path | None]]:
    qwen27_anchor = resolve_checkpoint(QWEN27_ANCHOR)
    qwen27_spcr = None
    if (QWEN27_SPCR / "SKIPPED.txt").is_file():
        note("Qwen3.8-27B SPCR queue skipped; its IFEval row remains unresolved")
    else:
        while not (QWEN27_SPCR / "DISPATCHED.txt").is_file() and not (QWEN27_SPCR / "SKIPPED.txt").is_file():
            time.sleep(60)
        if (QWEN27_SPCR / "DISPATCHED.txt").is_file():
            qwen27_spcr_receipt = read_kv(QWEN27_SPCR / "DISPATCHED.txt")
            qwen27_spcr_output = Path(qwen27_spcr_receipt.get("output", ""))
            wait_terminal(qwen27_spcr_output)
            if (qwen27_spcr_output / "COMPLETED.txt").is_file():
                qwen27_spcr = qwen27_spcr_output / "quality/quality/final/model"
    qwen32_spcr = resolve_qwen32_spcr()

    return {
        "qwen3_4b": {
            "source": BASE_MODELS["qwen3_4b"], "anchor": QWEN4_ANCHOR, "spcr": QWEN4_SPCR,
        },
        "qwen3_8b": {
            "source": BASE_MODELS["qwen3_8b"], "anchor": QWEN8_ANCHOR, "spcr": QWEN8_SPCR,
        },
        "qwen3_14b": {
            "source": qwen14_source, "anchor": QWEN14_ANCHOR, "spcr": QWEN14_SPCR,
        },
        "qwen3_32b": {
            "source": BASE_MODELS["qwen3_32b"], "anchor": QWEN32_ANCHOR, "spcr": qwen32_spcr,
        },
        "qwen3_8_27b": {
            "source": BASE_MODELS["qwen3_8_27b"], "anchor": qwen27_anchor, "spcr": qwen27_spcr,
        },
    }


def build_tasks(checkpoints: dict[str, dict[str, Path]]) -> list[Task]:
    tasks = []
    for model, conditions in checkpoints.items():
        for condition, checkpoint in conditions.items():
            if checkpoint is None:
                continue
            large = model in {"qwen3_32b", "qwen3_8_27b"}
            # Pair Qwen3-8B SPCR IFEval across two otherwise idle A100s when
            # the queue has both available. Its quantized checkpoint is small
            # enough for one card, but the eight-card run should not strand a
            # second free GPU when the six-root limit is already reached.
            qwen8_spcr = model == "qwen3_8b" and condition == "spcr"
            min_free_gib = {
                "qwen3_4b": 14,
                "qwen3_8b": 22,
                "qwen3_14b": 36,
                "qwen3_32b": 40,
                "qwen3_8_27b": 40,
            }[model]
            tasks.append(Task(
                model_key=f"{model}_{condition}_ifeval",
                condition=f"{MODEL_LABELS[model]} {CONDITION_LABELS[condition]}",
                checkpoint=checkpoint,
                gpu_count=2 if large or qwen8_spcr else 1,
                max_memory="36GiB" if large else "4GiB" if qwen8_spcr else "64GiB",
                min_free_gib=min_free_gib,
            ))
    return tasks


def active_roots() -> int:
    output = subprocess.check_output(["ps", "-eo", "stat=,args="], text=True)
    count = 0
    for line in output.splitlines():
        pieces = line.strip().split(maxsplit=1)
        if len(pieces) != 2 or pieces[0].startswith("Z"):
            continue
        try:
            argv = shlex.split(pieces[1])
        except ValueError:
            continue
        if len(argv) >= 2 and argv[0] == "bash" and "/code/research_propagation/run_" in argv[1] and argv[1].endswith(".sh"):
            count += 1
    return count


def active_gpu_programs() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return len({line.strip() for line in output.splitlines() if line.strip().isdigit()})


def free_gpus(min_free_gib: int) -> list[int]:
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    candidates: list[tuple[int, int, int]] = []
    minimum_mib = min_free_gib * 1024
    for row in rows.splitlines():
        index, available, utilization = [item.strip() for item in row.split(",")]
        if int(index) in ALLOWED_GPU_IDS and int(available) >= minimum_mib:
            candidates.append((int(utilization), -int(available), int(index)))
    return [gpu for _, _, gpu in sorted(candidates)]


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
        result = json.loads((output / f"{task.model_key}.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        result.get("complete") is not True
        or result.get("task") != "ifeval"
        or result.get("model_key") != task.model_key
        or result.get("lm_eval_version") != "0.4.4"
    ):
        return False
    generation = result.get("generation")
    if not isinstance(generation, dict):
        return False
    if task.model_key.startswith("qwen3_8_27b_"):
        return generation.get("enable_thinking") is True and generation.get("think_end_token") == "</think>"
    if task.model_key.startswith("qwen3_"):
        return generation.get("enable_thinking") is False and generation.get("think_end_token") is None
    return True


def active_task_run(task: Task) -> tuple[int, list[int], Path] | None:
    """Adopt a running evaluator for this cell rather than starting a duplicate."""
    rows = subprocess.check_output(["ps", "-eo", "pid=,stat=,args="], text=True)
    for row in rows.splitlines():
        fields = row.strip().split(maxsplit=2)
        if len(fields) != 3 or fields[1].startswith("Z"):
            continue
        try:
            pid = int(fields[0])
            argv = shlex.split(fields[2])
        except ValueError:
            continue
        if not any(arg.endswith("evaluate_ifeval_lm_eval_cached_20261023.py") for arg in argv):
            continue
        try:
            key = argv[argv.index("--model-key") + 1]
            result_path = Path(argv[argv.index("--output") + 1])
        except (ValueError, IndexError):
            continue
        output = result_path.parent
        if key != task.model_key or (output / "COMPLETED.txt").is_file() or (output / "FAILED.txt").is_file():
            continue
        try:
            environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            visible = next(
                item.decode().split("=", 1)[1]
                for item in environment
                if item.startswith(b"CUDA_VISIBLE_DEVICES=")
            )
            gpus = [int(value) for value in visible.split(",") if value.strip().isdigit()]
        except (OSError, StopIteration, ValueError):
            gpus = []
        return pid, gpus, output
    return None


def run_tasks(tasks: list[Task]) -> tuple[list[str], list[str]]:
    active: dict[int, tuple[Task, list[int], Path, subprocess.Popen[bytes] | None]] = {}
    completed: list[str] = []
    failed: list[str] = []
    pending: list[Task] = []

    for task in tasks:
        task_root = QUEUE / task.name
        task_root.mkdir(parents=True, exist_ok=True)
        prior_outputs = sorted(
            RESULTS.glob(f"{task.model_key}_*"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        prior = next((path for path in prior_outputs if complete_result(path, task)), None)
        if prior is not None:
            completed.append(task.name)
            (task_root / "SKIPPED_EXISTING.txt").write_text(
                f"status=already_complete\nsource_output={prior}\n",
                encoding="utf-8",
            )
            note(f"skipped existing protocol-verified IFEval row: {task.name} output={prior}")
            continue
        running = active_task_run(task)
        if running is not None:
            pid, gpus, output = running
            active[pid] = (task, gpus, output, None)
            note(f"adopted running IFEval row: {task.name} pid={pid} gpus={gpus} output={output}")
            continue
        pending.append(task)

    while pending or active:
        for pid, (task, _, output, proc) in list(active.items()):
            if proc is not None and proc.poll() is None:
                continue
            if proc is None and pid_alive(pid):
                continue
            terminal_deadline = time.time() + 60
            while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
                if time.time() >= terminal_deadline:
                    (output / "FAILED.txt").write_text(
                        f"status=failed\nreason=runner_exited_without_terminal_receipt\n"
                        f"returncode={proc.returncode if proc is not None else 'unknown'}\n"
                        f"failed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                        encoding="utf-8",
                    )
                    break
                time.sleep(2)
            if complete_result(output, task):
                completed.append(task.name)
                note(f"IFEval complete with protocol receipt: {task.name}")
            elif (output / "COMPLETED.txt").is_file():
                pending.append(task)
                note(f"completed result uses the wrong evaluator protocol; queueing 0.4.4 rerun: {task.name}")
            else:
                failed.append(task.name)
                note(f"IFEval failed or has invalid protocol receipt: {task.name}")
            del active[pid]

        reserved = {gpu for _, gpus, _, _ in active.values() for gpu in gpus}
        while (
            pending
            and len(active) < MAX_ACTIVE_GPU_PROGRAMS
            and active_roots() < MAX_ACTIVE_GPU_PROGRAMS
            and active_gpu_programs() < MAX_ACTIVE_GPU_PROGRAMS
        ):
            large_active = sum(task.gpu_count == 2 for task, _, _, _ in active.values())
            task = None
            gpus: list[int] = []
            for candidate in pending:
                if candidate.gpu_count == 2 and large_active >= 2:
                    continue
                available = [
                    gpu
                    for gpu in free_gpus(candidate.min_free_gib)
                    if gpu not in reserved
                ]
                if len(available) >= candidate.gpu_count:
                    task = candidate
                    gpus = available[:candidate.gpu_count]
                    break
            if task is None:
                break

            task_root = QUEUE / task.name
            output = RESULTS / f"{task.name}_{time.strftime('%Y%m%d-%H%M%S')}"
            output.mkdir(parents=True, exist_ok=False)
            log_path = task_root / "launcher.log"
            log = log_path.open("w", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    "bash", str(RUNNER), ",".join(map(str, gpus)), task.model_key,
                    task.condition, str(task.checkpoint), str(output), task.max_memory,
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log.close()
            active[proc.pid] = (task, gpus, output, proc)
            reserved.update(gpus)
            pending.remove(task)
            (task_root / "DISPATCHED.txt").write_text(
                f"pid={proc.pid}\ngpus={','.join(map(str, gpus))}\ncheckpoint={task.checkpoint}\n"
                f"output={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                encoding="utf-8",
            )
            note(f"dispatched {task.name} pid={proc.pid} gpus={gpus}")
            time.sleep(5)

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
        if not RUNNER.is_file():
            raise FileNotFoundError(RUNNER)

        # Downloading is CPU/network only; begin while the existing GPU queues run.
        source_holder: dict[str, Path] = {}
        import threading

        source_thread = threading.Thread(
            target=lambda: source_holder.setdefault("path", download_qwen14_source()), daemon=True
        )
        source_thread.start()

        # The current model artifact is copied to the server before the queue is launched.
        wait_file(QWEN14_SPCR_TRANSFER)
        source_thread.join()

        small_models = {
            "qwen3_4b": {
                "source": BASE_MODELS["qwen3_4b"],
                "anchor": QWEN4_ANCHOR,
                "spcr": QWEN4_SPCR,
            },
            "qwen3_8b": {
                "source": BASE_MODELS["qwen3_8b"],
                "anchor": QWEN8_ANCHOR,
                "spcr": QWEN8_SPCR,
            },
            "qwen3_14b": {
                "source": source_holder["path"],
                "anchor": QWEN14_ANCHOR,
                "spcr": QWEN14_SPCR,
            },
        }
        small_tasks = build_tasks(small_models)
        for task in small_tasks:
            if not (task.checkpoint / "config.json").is_file():
                raise FileNotFoundError(f"missing {task.model_key} checkpoint config: {task.checkpoint}")
        (QUEUE / "early_small_model_task_manifest.json").write_text(
            json.dumps(
                [
                    {
                        "model_key": task.model_key,
                        "checkpoint": str(task.checkpoint),
                        "gpu_count": task.gpu_count,
                        "min_free_memory_per_gpu_gib": task.min_free_gib,
                    }
                    for task in small_tasks
                ],
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        note("dispatching the 9 ready Qwen 4B/8B/14B IFEval cells before large-model dependencies")
        early_completed, early_failed = run_tasks(small_tasks)
        note(
            "early small-model IFEval batch terminal: "
            f"completed={len(early_completed)} failed={len(early_failed)}"
        )

        wait_existing_queues()
        checkpoints = resolve_checkpoints(source_holder["path"])
        for model, rows in checkpoints.items():
            for condition, checkpoint in rows.items():
                if checkpoint is None:
                    continue
                if not (checkpoint / "config.json").is_file():
                    raise FileNotFoundError(f"missing {model} {condition} checkpoint config: {checkpoint}")

        tasks = build_tasks(checkpoints)
        if len(tasks) != 15:
            available = {task.model_key for task in tasks}
            expected = {
                f"{model}_{condition}_ifeval"
                for model in checkpoints
                for condition in ("source", "anchor", "spcr")
            }
            unresolved = sorted(expected - available)
            (QUEUE / "unresolved_cells.json").write_text(
                json.dumps(unresolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            note(f"{len(unresolved)} IFEval cells lack a finished checkpoint and cannot be launched")
        if not tasks:
            raise RuntimeError("no Qwen IFEval cell has a completed checkpoint")
        task_manifest = [
            {
                "model_key": task.model_key,
                "condition": task.condition,
                "checkpoint": str(task.checkpoint),
                "gpu_count": task.gpu_count,
                "max_memory_per_gpu": task.max_memory,
                "min_free_memory_per_gpu_gib": task.min_free_gib,
            }
            for task in tasks
        ]
        (QUEUE / "task_manifest.json").write_text(
            json.dumps(task_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        note("prepared all 15 missing Table-1 Qwen IFEval cells")
        completed, failed = run_tasks(tasks)
        status = "complete" if len(completed) == 15 and not failed else "partial"
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={status}\nexpected=15\ncompleted={len(completed)}\nfailed={len(failed)}\n"
            f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
