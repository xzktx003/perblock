#!/usr/bin/env python3
"""Sequence verified Feishu gap-fill phases on server 28 under the six-card cap."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
STAMP = os.environ.get("PERBLOCK_EXPERIMENT_STAMP", "")
if not STAMP:
    raise RuntimeError("PERBLOCK_EXPERIMENT_STAMP is required")

INITIAL_QUEUE = Path(os.environ.get(
    "TABLE1_MISSING_QUEUE",
    str(RESULTS / "logs" / f"table1_missing_six_cards_gpu28_{STAMP}"),
))
FOLLOWUP_QUEUE = RESULTS / "logs" / f"gapfill_followups_gpu28_{STAMP}"
SOURCE_QUEUE = RESULTS / "logs" / f"llama31_70b_source_gpu28_{STAMP}"
ANCHOR_QUEUE = RESULTS / "logs" / f"llama31_70b_autoround_gpu28_{STAMP}"
SPCR_QUEUE = RESULTS / "logs" / f"llama31_70b_spcr_gpu28_{STAMP}"
STATE_DIR = RESULTS / "logs" / f"feishu_gapfill_sequence_gpu28_{STAMP}"
MANIFEST = STATE_DIR / "manifest.json"
REPORT = PROJECT / "report" / f"feishu_gapfill_sequence_gpu28_{STAMP}_实验报告.md"

FOLLOWUP_SCRIPT = PROJECT / "code/research_propagation/dispatch_gapfill_followups_gpu28_20261027.py"
ANCHOR_WATCHER = PROJECT / "code/research_propagation/dispatch_llama31_70b_autoround_after_bf16_20261024.sh"
SPCR_WATCHER = PROJECT / "code/research_propagation/dispatch_llama31_70b_instruct_spcr_after_autoround_20261024.sh"
TERMINAL = {"complete", "partial", "skipped", "failed"}
PHASE1_TASKS = (
    "qwen27_lane",
    "llama31_8b_spcr_e15",
    "llama31_8b_deployment_pair",
    "llama2_7b_deployment_pair",
    "qwen3_32b_spcr_six_task_accuracy",
    "qwen32_deployment_pair",
)
TASKS_8 = {
    "arc_challenge", "arc_easy", "hellaswag", "lambada_openai",
    "piqa", "boolq", "mmlu", "winogrande",
}
SOURCE_ACCURACY_REUSE = RESULTS / "llama31_70b_instruct_bf16_source_reference_20261027-212604/eight_tasks_lm_eval_0_4_4.json"
SOURCE_IFEVAL_REUSE = RESULTS / "llama31_70b_float_source_ifeval_gpu0-1-2_backfill_20261028-071401/llama31_70b_float_source_ifeval.json"

state: dict[str, Any] = {
    "status": "running",
    "stamp": STAMP,
    "document": "APhqdT2jMo2m2SxaSF9cpBdXnch",
    "document_revision": 1220,
    "initial_queue": str(INITIAL_QUEUE),
    "followup_queue": str(FOLLOWUP_QUEUE),
    "source_queue": str(SOURCE_QUEUE),
    "autoround_queue": str(ANCHOR_QUEUE),
    "spcr_queue": str(SPCR_QUEUE),
    "report_path": str(REPORT),
    "phase": "waiting_table1_queue",
    "experiments": {},
}


def now() -> str:
    return datetime.now().astimezone().isoformat()


def save_state() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = now()
    tmp = MANIFEST.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report_text(), encoding="utf-8")


def report_text() -> str:
    rows = []
    for name, item in state.get("experiments", {}).items():
        rows.append(
            f"| {name} | {item.get('status', '待启动')} | "
            f"`{item.get('output', item.get('queue', ''))}` |"
        )
    if not rows:
        rows.append("| 后续缺项队列 | 等待表1六卡队列终态 | — |")
    return "\n".join([
        f"# 飞书实验缺项接续调度报告（{STAMP}）", "",
        "## 实验目的", "",
        "在表1与表3首批补测结束后接续 Qwen3.8-27B SPCR及Llama3.1-70B AutoRound→SPCR链；严格限制同时使用的物理GPU不超过六张。", "",
        "## 实验原理", "",
        "同一模型的锚点和 SPCR 使用已冻结 checkpoint 做配对；70B AutoRound 与 SPCR 依赖前序完整回执。只有完整质量摘要、完整逐任务准确率、541 条 IFEval 样本及配对部署回执才作为可回填证据。CIRS 未接受的 SPCR 不生成质量数值。", "",
        "## 实验步骤", "",
        "1. 等待表1与表3六卡调度器写入 COMPLETED/PARTIAL 终态，复用已完整的结果。",
        "2. 只运行当前空白单元格所需的 Qwen27 SPCR、Llama70 AutoRound/SPCR与成对部署测试；表中已有的结果不重跑。",
        "3. 验证 Llama70 浮点源已有八任务与 IFEval 完整回执后，为依赖派发器发布复用回执；不重跑源模型评测。",
        "4. 70B SPCR 结束后运行其配对部署测试；最终仅把文档仍为空且证据完整的单元格交给回填步骤。", "",
        "## 实验配置", "", "| 项目 | 配置 |", "|---|---|",
        "| 文档依据 | APhqdT2jMo2m2SxaSF9cpBdXnch，revision 1220 |",
        "| 模型 | Qwen3.8-27B、Qwen3-32B、Llama2-7B、Llama3.1-8B-Instruct、Llama3.1-70B-Instruct |",
        "| 质量评测 | WikiText-2 test、C4 validation，seqlen=2048；模型主表对应六任务/八任务配置 |",
        "| IFEval | lm-eval-harness 0.4.4；541 prompts；prompt-level strict accuracy |",
        "| 部署评测 | 同一硬件配对 prefill、decode 与显存；复用仓库固定 benchmark runner |",
        "| 硬件/并发 | server 28，8×A100 80GB 可见；最多同时使用 6 张物理 GPU；70B AutoRound/SPCR各使用 GPU 0–5 |",
        "| 种子 | 不安排 seed 重复；使用各冻结实验配置中的 seed 42 |", "",
        "## 实验结果与运行状态", "",
        "| 实验 | 状态 | 结果目录/队列 |", "|---|---|---|", *rows, "",
        f"当前调度阶段：`{state.get('phase')}`；总状态：`{state.get('status')}`。", "",
        "## 结果边界", "",
        "本报告记录接续状态。表1队列的中断部分不作为指标；本调度器只复用通过完整性检查的结果。附录 D 中明确记载 CIRS 拒绝、接受数为零或基线质量门不通过的配对保持空白。", "",
        f"队列状态文件：`{MANIFEST}`", "",
    ])


def note(message: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with (STATE_DIR / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{now()} {message}\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def update(phase: str, key: str | None = None, **fields: Any) -> None:
    state["phase"] = phase
    if key:
        state["experiments"][key] = {"updated_at": now(), **fields}
    save_state()
    note(f"phase={phase}; key={key}; fields={fields}")


def wait_for_marker(root: Path, markers: tuple[str, ...], label: str) -> str:
    note(f"waiting for terminal marker: {label} at {root}")
    while True:
        for marker in markers:
            if (root / marker).is_file():
                note(f"terminal marker found: {label}: {marker}")
                return marker
        time.sleep(300)


def launch_followups() -> subprocess.Popen[bytes]:
    if not FOLLOWUP_SCRIPT.is_file():
        raise FileNotFoundError(FOLLOWUP_SCRIPT)
    env = os.environ.copy()
    env.update({
        "PERBLOCK_EXPERIMENT_STAMP": STAMP,
        "QWEN_TABLE1_IFEVAL_QUEUE": str(INITIAL_QUEUE),
        "GAPFILL_FOLLOWUP_QUEUE": str(FOLLOWUP_QUEUE),
        "LLAMA70_SOURCE_QUEUE": str(SOURCE_QUEUE),
        "LLAMA70_AUTOROUND_QUEUE": str(ANCHOR_QUEUE),
        "LLAMA70_SPCR_QUEUE": str(SPCR_QUEUE),
    })
    log = (STATE_DIR / "followups.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(PYTHON), "-u", str(FOLLOWUP_SCRIPT)],
        cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    log.close()
    state["followup_dispatcher_pid"] = proc.pid
    update("followups_running", "followup_dispatcher", status="running", pid=proc.pid, queue=str(FOLLOWUP_QUEUE))
    return proc


def wait_phase1(proc: subprocess.Popen[bytes]) -> dict[str, Any]:
    note("waiting for Qwen27 and ready Table16 pairs; sleeping 300 seconds between checks")
    while True:
        path = FOLLOWUP_QUEUE / "manifest.json"
        if path.is_file():
            manifest = read_json(path)
            tasks = manifest.get("tasks", {})
            if all(name in tasks and tasks[name].get("status") in TERMINAL for name in PHASE1_TASKS):
                state["phase1_task_status"] = {name: tasks[name] for name in PHASE1_TASKS}
                save_state()
                return manifest
        if proc.poll() is not None and not any(
            (FOLLOWUP_QUEUE / marker).is_file() for marker in ("COMPLETED.txt", "PARTIAL.txt", "FAILED.txt")
        ):
            raise RuntimeError(f"follow-up dispatcher exited {proc.returncode} before phase-one tasks resolved")
        time.sleep(300)


def validate_source_task() -> tuple[Path, Path, Path]:
    status_path_value = state.get("source_status_path")
    if not status_path_value:
        manifest = read_json(INITIAL_QUEUE / "manifest.json")
        matches = [row for row in manifest.get("tasks", []) if row.get("task_key") == "llama31_70b_source_combined"]
        if len(matches) != 1 or not matches[0].get("status_path"):
            raise RuntimeError("Table1 manifest does not contain exactly one Llama70 source task receipt")
        status_path_value = matches[0]["status_path"]
    task_status = read_json(Path(status_path_value))
    if task_status.get("status") != "complete":
        raise RuntimeError(f"Llama70 source chain did not complete: {task_status.get('status')}")
    accuracy_path = Path(task_status.get("accuracy_result", ""))
    ifeval_path = Path(task_status.get("ifeval_result", ""))
    accuracy = read_json(accuracy_path)
    if (
        accuracy.get("complete") is not True
        or int(accuracy.get("completed_tasks", 0)) != 8
        or set(accuracy.get("tasks", [])) != TASKS_8
        or set(accuracy.get("task_metrics", {})) != TASKS_8
    ):
        raise RuntimeError(f"Llama70 source eight-task result is incomplete: {accuracy_path}")
    source_model = Path(str(accuracy.get("model", "")))
    if not (source_model / "config.json").is_file():
        raise RuntimeError(f"Llama70 source model is unavailable: {source_model}")
    ifeval = read_json(ifeval_path)
    if (
        ifeval.get("complete") is not True
        or ifeval.get("lm_eval_version") != "0.4.4"
        or int(ifeval.get("num_prompts", 0)) != 541
        or ifeval.get("table_metric") != "prompt_level_strict_acc,none"
    ):
        raise RuntimeError(f"Llama70 source IFEval result is incomplete: {ifeval_path}")
    return accuracy_path.parent, accuracy_path, ifeval_path


def ensure_source_task_complete() -> None:
    manifest = read_json(INITIAL_QUEUE / "manifest.json")
    matches = [row for row in manifest.get("tasks", []) if row.get("task_key") == "llama31_70b_source_combined"]
    status_path = Path(matches[0]["status_path"]) if len(matches) == 1 and matches[0].get("status_path") else None
    task_status = read_json(status_path) if status_path is not None and status_path.is_file() else {}
    if task_status.get("status") == "complete":
        if status_path is not None:
            state["source_status_path"] = str(status_path)
            save_state()
        return
    accuracy = read_json(SOURCE_ACCURACY_REUSE)
    ifeval = read_json(SOURCE_IFEVAL_REUSE)
    source_model = Path(str(accuracy.get("model", "")))
    if not (source_model / "config.json").is_file():
        raise RuntimeError(f"Llama70 source model is unavailable: {source_model}")
    if (
        accuracy.get("complete") is not True
        or int(accuracy.get("completed_tasks", 0)) != 8
        or set(accuracy.get("tasks", [])) != TASKS_8
        or set(accuracy.get("task_metrics", {})) != TASKS_8
        or ifeval.get("complete") is not True
        or ifeval.get("lm_eval_version") != "0.4.4"
        or int(ifeval.get("num_prompts", 0)) != 541
        or ifeval.get("table_metric") != "prompt_level_strict_acc,none"
    ):
        raise RuntimeError("Existing Llama70 source metrics are not complete under the current protocol")
    reuse_status_path = STATE_DIR / "llama70_source_reuse_status.json"
    reuse_status_path.write_text(json.dumps({
        "status": "complete",
        "accuracy_result": str(SOURCE_ACCURACY_REUSE),
        "ifeval_result": str(SOURCE_IFEVAL_REUSE),
        "source_model": str(source_model),
        "reused_existing_complete_results": True,
        "document_revision": 1220,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    state["source_status_path"] = str(reuse_status_path)
    save_state()
    note("reusing the complete Llama70 source eight-task and IFEval receipts; no source evaluation rerun")


def publish_source_receipt() -> None:
    ensure_source_task_complete()
    output, accuracy_path, ifeval_path = validate_source_task()
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "COMPLETED.txt"
    marker.write_text(
        f"status=complete\nsource=table1_combined_chain\naccuracy={accuracy_path}\n"
        f"ifeval={ifeval_path}\ncompleted_at={now()}\n",
        encoding="utf-8",
    )
    SOURCE_QUEUE.mkdir(parents=True, exist_ok=True)
    (SOURCE_QUEUE / "DISPATCHED.txt").write_text(
        f"status=dispatched\noutput={output}\naccuracy={accuracy_path}\nifeval={ifeval_path}\n"
        f"reused_completed_source=true\ncompleted_at={now()}\n",
        encoding="utf-8",
    )
    (SOURCE_QUEUE / "COMPLETED.txt").write_text(
        f"status=complete\noutput={output}\ncompleted_at={now()}\n", encoding="utf-8"
    )
    update("source_verified", "llama31_70b_source", status="complete", output=str(output), accuracy=str(accuracy_path), ifeval=str(ifeval_path))


def launch_70b_watchers() -> None:
    for queue in (ANCHOR_QUEUE, SPCR_QUEUE):
        if queue.exists() and any((queue / marker).exists() for marker in ("DISPATCHED.txt", "SKIPPED.txt", "FAILED.txt")):
            raise RuntimeError(f"refusing to reuse resolved Llama70 queue: {queue}")
    env = os.environ.copy()
    env.update({
        "LLAMA70_SOURCE_QUEUE": str(SOURCE_QUEUE),
        "LLAMA70_AUTOROUND_QUEUE": str(ANCHOR_QUEUE),
        "LLAMA70_SPCR_QUEUE": str(SPCR_QUEUE),
        "LLAMA70_GPU_LIST": "0,1,2,3,4,5",
    })
    if not ANCHOR_WATCHER.is_file() or not SPCR_WATCHER.is_file():
        raise FileNotFoundError("Llama70 AutoRound/SPCR watcher script is missing")
    for name, script in (("llama70_autoround", ANCHOR_WATCHER), ("llama70_spcr", SPCR_WATCHER)):
        log = (STATE_DIR / f"{name}.watcher.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            ["bash", str(script)], cwd=PROJECT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log.close()
        state[f"{name}_watcher_pid"] = proc.pid
    update("llama70_chain_dispatched", "llama31_70b_autoround_spcr", status="watching", queues=[str(ANCHOR_QUEUE), str(SPCR_QUEUE)], gpu_ids=list(range(6)))


def wait_upstream(queue: Path, label: str) -> str:
    marker = wait_for_marker(queue, ("DISPATCHED.txt", "SKIPPED.txt", "FAILED.txt"), label)
    if marker != "DISPATCHED.txt":
        return marker
    receipt = {}
    for line in (queue / marker).read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            receipt[key] = value
    output = Path(receipt.get("output", ""))
    if not str(output) or output == Path("."):
        raise RuntimeError(f"{label} receipt lacks output path")
    return wait_for_marker(output, ("COMPLETED.txt", "FAILED.txt"), label + " output")


def main() -> None:
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lock_file = (STATE_DIR / "sequence.lock").open("a+")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("a sequence process already owns this run stamp") from exc
    if MANIFEST.is_file():
        prior = read_json(MANIFEST)
        if prior.get("stamp") != STAMP or prior.get("phase") != "waiting_table1_queue":
            raise RuntimeError("existing sequence state is not resumable at the Table 1 wait phase")
        state.update(prior)
    else:
        save_state()
    initial_marker = wait_for_marker(
        INITIAL_QUEUE, ("COMPLETED.txt", "PARTIAL.txt", "FAILED.txt", "CANCELLED.txt"), "Table1 initial queue"
    )
    if initial_marker == "CANCELLED.txt":
        raise RuntimeError("Table1 queue was cancelled; refusing to relaunch follow-up experiments automatically")

    followup_proc = launch_followups()
    phase1 = wait_phase1(followup_proc)
    update("phase1_complete", "phase1", status="complete", task_status=state["phase1_task_status"])

    publish_source_receipt()
    launch_70b_watchers()

    anchor_marker = wait_upstream(ANCHOR_QUEUE, "Llama70 AutoRound")
    state["experiments"]["llama31_70b_autoround"] = {"status": "complete" if anchor_marker == "COMPLETED.txt" else "failed", "queue": str(ANCHOR_QUEUE)}
    save_state()
    spcr_marker = wait_upstream(SPCR_QUEUE, "Llama70 SPCR")
    state["experiments"]["llama31_70b_spcr"] = {"status": "complete" if spcr_marker == "COMPLETED.txt" else "failed", "queue": str(SPCR_QUEUE)}
    save_state()

    followup_marker = wait_for_marker(
        FOLLOWUP_QUEUE, ("COMPLETED.txt", "PARTIAL.txt", "FAILED.txt"), "Table16 and Qwen27 follow-up queue"
    )
    state["followup_terminal_marker"] = followup_marker
    state["followup_status"] = read_json(FOLLOWUP_QUEUE / "manifest.json").get("status") if (FOLLOWUP_QUEUE / "manifest.json").is_file() else "unknown"
    state["phase"] = "complete" if followup_marker == "COMPLETED.txt" else "partial"
    state["status"] = state["phase"]
    state["completed_at"] = now()
    save_state()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        state["status"] = "partial"
        state["phase"] = "error"
        state["error"] = f"{type(exc).__name__}: {exc}"
        state["failed_at"] = now()
        try:
            save_state()
            note(state["error"])
        finally:
            raise
