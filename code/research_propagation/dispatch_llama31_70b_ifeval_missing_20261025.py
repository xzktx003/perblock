#!/usr/bin/env python3
"""Queue the three missing Llama3.1-70B IFEval cells after their checkpoints are ready."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RESULTS = PROJECT / "code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
LOGS = RESULTS / "logs"
QUEUE = Path(os.environ.get("LLAMA70_IFEVAL_QUEUE", str(LOGS / "llama31_70b_ifeval_missing_gpu28_20261025")))
RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
SOURCE_MODEL = Path("/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF")

SOURCE_QUEUE = Path(os.environ.get(
    "LLAMA70_SOURCE_QUEUE",
    str(LOGS / "llama31_70b_instruct_bf16_source_reference_after_qwen27_20261024"),
))
ANCHOR_QUEUE = Path(os.environ.get(
    "LLAMA70_AUTOROUND_QUEUE",
    str(LOGS / "llama31_70b_instruct_autoround_after_bf16_20261024"),
))
SPCR_QUEUE = Path(os.environ.get(
    "LLAMA70_SPCR_QUEUE",
    str(LOGS / "llama31_70b_instruct_spcr_after_autoround_20261024"),
))
QWEN_IFEVAL_QUEUE = Path(os.environ.get(
    "QWEN_TABLE1_IFEVAL_QUEUE",
    str(LOGS / "qwen_table1_ifeval_missing_20261025"),
))

MAX_ROOTS = 6
GPUS_PER_TASK = 4
MAX_PARALLEL_TASKS = 1
MAX_MEMORY = "36GiB"
EXPECTED_PROMPTS = 541
# Server 28 now exposes all eight cards; concurrency is limited by process count.
ALLOWED_GPU_IDS = set(range(8))
MAX_ACTIVE_GPU_PROGRAMS = 6
CHECKPOINT_METADATA = {
    "config.json", "generation_config.json", "quantization_config.json",
    "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt",
}
CHECKPOINT_WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".model", ".tiktoken"}


@dataclass(frozen=True)
class Task:
    key: str
    condition: str
    checkpoint: Path


def note(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_kv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value
    return values


def wait_upstream(queue: Path, label: str) -> Path:
    note(f"waiting for {label} dispatch receipt")
    while not (queue / "DISPATCHED.txt").is_file():
        if (queue / "SKIPPED.txt").is_file() or (queue / "FAILED.txt").is_file():
            raise RuntimeError(f"{label} queue was skipped or failed: {queue}")
        time.sleep(300)
    receipt = read_kv(queue / "DISPATCHED.txt")
    output_value = receipt.get("output", "")
    if not output_value:
        raise RuntimeError(f"{label} dispatch receipt has no output path: {queue}")
    output = Path(output_value)
    while not (output / "COMPLETED.txt").is_file() and not (output / "FAILED.txt").is_file():
        time.sleep(300)
    if (output / "FAILED.txt").is_file():
        raise RuntimeError(f"{label} run failed: {output / 'FAILED.txt'}")
    note(f"{label} checkpoint output completed: {output}")
    return output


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
        if (
            len(argv) >= 2
            and argv[0] == "bash"
            and "code/research_propagation/run_" in argv[1]
            and argv[1].endswith(".sh")
        ):
            count += 1
        elif "resume_qwen3_32b_spcr_quality_20261026.py" in fields[1]:
            count += 1
    return count


def active_gpu_programs() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return len({line.strip() for line in output.splitlines() if line.strip().isdigit()})


def free_gpus() -> list[int]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    active_uuids = {
        line.strip()
        for line in subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        if line.strip()
    }
    free: list[int] = []
    for row in rows.splitlines():
        index_text, uuid, memory_text = [item.strip() for item in row.split(",")]
        index, memory_free = int(index_text), int(memory_text)
        if index in ALLOWED_GPU_IDS and uuid not in active_uuids and memory_free >= 38 * 1024:
            free.append(index)
    return sorted(free)


def checkpoint_fingerprint(model_path: Path) -> str:
    files = [
        path for path in model_path.rglob("*")
        if path.is_file() and (
            path.name in CHECKPOINT_METADATA or path.suffix in CHECKPOINT_WEIGHT_SUFFIXES
        )
    ]
    if not any(path.suffix in CHECKPOINT_WEIGHT_SUFFIXES for path in files):
        raise RuntimeError(f"checkpoint has no recognized weight files: {model_path}")
    manifest = [
        {
            "path": path.relative_to(model_path).as_posix(),
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in sorted(files)
    ]
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def complete_result(output: Path, task: Task) -> bool:
    result_path = output / f"{task.key}.json"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    try:
        score = float(result["table_score_percent"])
        expected_fingerprint = checkpoint_fingerprint(task.checkpoint)
        samples = (output / f"{task.key}_samples.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return False
    generation = result.get("generation") or {}
    return (
        (output / "COMPLETED.txt").is_file()
        and result.get("complete") is True
        and result.get("task") == "ifeval"
        and result.get("model_key") == task.key
        and result.get("condition") == task.condition
        and result.get("model") == str(task.checkpoint.resolve())
        and result.get("lm_eval_version") == "0.4.4"
        and result.get("protocol_version") == "ifeval_explicit_chat_template_v2"
        and int(result.get("num_prompts", 0)) == EXPECTED_PROMPTS
        and result.get("table_metric") == "prompt_level_strict_acc,none"
        and result.get("checkpoint_fingerprint") == expected_fingerprint
        and generation.get("enable_thinking") is None
        and generation.get("think_end_token") is None
        and generation.get("chat_template_control_applied") is False
        and generation.get("think_trace_filter_applied") is False
        and math.isfinite(score)
        and 0 <= score <= 100
        and len(samples) == EXPECTED_PROMPTS
    )


def find_existing(task: Task) -> Path | None:
    outputs = sorted(RESULTS.glob(f"{task.key}_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((path for path in outputs if complete_result(path, task)), None)


def write_report(tasks: list[Task], outputs: dict[str, Path]) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = PROJECT / "report" / f"llama31_70b_ifeval_gapfill_{stamp}_实验报告.md"
    rows = [
        f"# Llama3.1-70B-Instruct IFEval补测报告（{stamp}）",
        "",
        "## 实验目的",
        "",
        "补齐飞书论文第5.2节表1(d)中Llama3.1-70B-Instruct浮点源、AutoRound锚点和融合SPCR三种条件的IFEval结果。",
        "",
        "## 实验原理",
        "",
        "使用lm-eval-harness官方IFEval任务，对541条指令约束样本进行零样本生成与规则判定；主表报告prompt-level strict accuracy。",
        "",
        "## 实验步骤",
        "",
        "1. 使用同一模型版本的浮点源、AutoRound锚点和完整SPCR检查点。",
        "2. 以BF16、batch size 1和官方chat template运行541条IFEval样本。",
        "3. 校验完整prompt数、任务身份及prompt-level strict指标后归档结果。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        "| 模型 | Llama3.1-70B-Instruct；浮点源、AutoRound锚点、融合SPCR |",
        "| 数据集 | lm-eval IFEval，541条，zero-shot |",
        "| 生成 | BF16；batch=1；官方chat template；生成参数按IFEval任务配置（精确值见结果JSON回执） |",
        "| 工具 | lm-eval-harness（版本见结果JSON回执）；本地缓存权重与数据 |",
        "| 硬件 | NVIDIA A100-SXM4-80GB；每项4卡，单卡显存上限36 GiB |",
        "",
        "## 实验结果",
        "",
        "| 条件 | Prompt strict (%) | Instruction strict (%) | Prompt loose (%) | Instruction loose (%) | 输出目录 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for task in tasks:
        payload = json.loads((outputs[task.key] / f"{task.key}.json").read_text(encoding="utf-8"))
        metrics = payload["metrics"]
        names = (
            "prompt_level_strict_acc,none",
            "inst_level_strict_acc,none",
            "prompt_level_loose_acc,none",
            "inst_level_loose_acc,none",
        )
        scores = " | ".join(f"{100 * float(metrics[name]):.4f}" for name in names)
        rows.append(f"| {task.condition} | {scores} | `{outputs[task.key]}` |")
    rows.extend(["", "## 结果文件", "", f"- 详细JSON与逐样本日志保存在各输出目录。", f"- 输出根目录：`{RESULTS}`", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(rows), encoding="utf-8")
    return report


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
        (QUEUE / "state.txt").write_text(
            f"pid={os.getpid()}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        if not RUNNER.is_file():
            raise FileNotFoundError(RUNNER)
        if not (SOURCE_MODEL / "config.json").is_file():
            raise FileNotFoundError(SOURCE_MODEL / "config.json")

        source_output = wait_upstream(SOURCE_QUEUE, "Llama3.1-70B source")
        anchor_output = wait_upstream(ANCHOR_QUEUE, "Llama3.1-70B AutoRound")
        spcr_output = wait_upstream(SPCR_QUEUE, "Llama3.1-70B SPCR")
        note("waiting for the queued Qwen Table 1 IFEval batch to reach a terminal state")
        terminal_markers = ("COMPLETED.txt", "PARTIAL.txt", "FAILED.txt")
        while not any((QWEN_IFEVAL_QUEUE / marker).is_file() for marker in terminal_markers):
            time.sleep(300)
        anchor_path = Path((anchor_output / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
        spcr_path = spcr_output / "quality/quality/final/model"
        checkpoints = {
            "source": SOURCE_MODEL,
            "anchor": anchor_path,
            "spcr": spcr_path,
        }
        for condition, checkpoint in checkpoints.items():
            if not (checkpoint / "config.json").is_file():
                raise FileNotFoundError(f"Llama3.1-70B {condition} config missing: {checkpoint}")

        tasks = [
            Task("llama31_70b_float_source_ifeval", "Llama3.1-70B-Instruct 浮点源", SOURCE_MODEL),
            Task("llama31_70b_autoround_anchor_ifeval", "Llama3.1-70B-Instruct AutoRound锚点", anchor_path),
            Task("llama31_70b_spcr_e13_ifeval", "Llama3.1-70B-Instruct 融合SPCR", spcr_path),
        ]
        outputs: dict[str, Path] = {}
        pending: list[Task] = []
        for task in tasks:
            prior = find_existing(task)
            if prior:
                outputs[task.key] = prior
                task_queue = QUEUE / task.key
                task_queue.mkdir(parents=True, exist_ok=True)
                (task_queue / "REUSED.txt").write_text(
                    f"status=complete\noutput={prior}\nreused_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                note(f"reusing complete, protocol-verified result: {task.key} at {prior}")
            else:
                pending.append(task)

        active: dict[int, tuple[Task, list[int], Path, subprocess.Popen[bytes]]] = {}
        failures: list[str] = []
        attempts: dict[str, int] = {task.key: 0 for task in pending}
        while pending or active:
            for pid, (task, _, output, proc) in list(active.items()):
                if proc.poll() is None:
                    continue
                if complete_result(output, task):
                    outputs[task.key] = output
                    note(f"completed protocol-verified IFEval result: {task.key}")
                else:
                    if attempts.get(task.key, 0) < 2:
                        pending.append(task)
                        note(f"failed or invalid IFEval attempt; queued one retry: {task.key}; output={output}")
                    else:
                        failures.append(task.key)
                        note(f"failed or invalid IFEval receipt after retry: {task.key}; output={output}")
                del active[pid]

            reserved = {gpu for _, gpus, _, _ in active.values() for gpu in gpus}
            while (
                pending
                and len(active) < MAX_PARALLEL_TASKS
                and active_roots() < MAX_ROOTS
                and active_gpu_programs() < MAX_ACTIVE_GPU_PROGRAMS
            ):
                candidates = [gpu for gpu in free_gpus() if gpu not in reserved]
                if len(candidates) < GPUS_PER_TASK:
                    break
                task = pending.pop(0)
                attempts[task.key] = attempts.get(task.key, 0) + 1
                gpus = candidates[:GPUS_PER_TASK]
                stamp = time.strftime("%Y%m%d-%H%M%S")
                output = RESULTS / f"{task.key}_{stamp}"
                output.mkdir(parents=True, exist_ok=False)
                task_queue = QUEUE / task.key
                task_queue.mkdir(parents=True, exist_ok=True)
                launcher = (task_queue / f"{stamp}.launcher.log").open("w", encoding="utf-8")
                proc = subprocess.Popen(
                    [
                        "bash", str(RUNNER), ",".join(map(str, gpus)), task.key,
                        task.condition, str(task.checkpoint), str(output), MAX_MEMORY,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=launcher,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                launcher.close()
                active[proc.pid] = (task, gpus, output, proc)
                reserved.update(gpus)
                (task_queue / "DISPATCHED.txt").write_text(
                    f"pid={proc.pid}\ngpus={','.join(map(str, gpus))}\ncheckpoint={task.checkpoint}\n"
                    f"output={output}\nstarted_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
                    encoding="utf-8",
                )
                note(f"dispatched {task.key} pid={proc.pid} gpus={gpus} output={output}")
                time.sleep(5)
            if pending or active:
                time.sleep(60)

        status = "complete" if len(outputs) == len(tasks) and not failures else "partial"
        report = write_report(tasks, outputs) if status == "complete" else ""
        if status == "complete":
            (QUEUE / "results_map.json").write_text(
                json.dumps({key: str(path) for key, path in outputs.items()}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        (QUEUE / "COMPLETED.txt").write_text(
            f"status={status}\nexpected={len(tasks)}\ncompleted={len(outputs)}\nfailed={len(failures)}\n"
            f"completed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\nreport={report}\n",
            encoding="utf-8",
        )
        if failures:
            (QUEUE / "FAILED_TASKS.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
        note(f"Llama70 IFEval queue terminal: {status}; completed={len(outputs)} failed={len(failures)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        QUEUE.mkdir(parents=True, exist_ok=True)
        note(f"dispatcher failed: {type(exc).__name__}: {exc}")
        (QUEUE / "FAILED.txt").write_text(
            f"status=failed\nerror={type(exc).__name__}: {exc}\n"
            f"failed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        raise
