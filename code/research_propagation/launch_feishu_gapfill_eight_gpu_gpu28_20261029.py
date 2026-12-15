#!/usr/bin/env python3
"""Run the currently missing Feishu Table 1 and Table 3 experiments on server 28."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
LOGS = RESULTS / "logs"
REPORTS = PROJECT / "report"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
WORKER = PROJECT / "code/research_propagation/run_table1_missing_chain_20261027.py"
IFEV_RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
QWEN27_SPCR_ACCURACY = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_six_tasks_gpu28_20261027.py"
QWEN27_RELOAD_DIAGNOSTIC = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_reload_diagnostic_20261029.sh"
LLAMA70_AUTOROUND_WATCHER = PROJECT / "code/research_propagation/dispatch_llama31_70b_autoround_after_bf16_20261024.sh"
LLAMA70_SPCR_WATCHER = PROJECT / "code/research_propagation/dispatch_llama31_70b_instruct_spcr_after_autoround_20261024.sh"
FOLLOWUP_MODULE = PROJECT / "code/research_propagation/dispatch_gapfill_followups_gpu28_20261027.py"
SOURCE_MODEL = Path("/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF")
SOURCE_ACCURACY = RESULTS / "llama31_70b_instruct_bf16_source_reference_20261027-212604/eight_tasks_lm_eval_0_4_4.json"
SOURCE_IFEVAL = RESULTS / "llama31_70b_float_source_ifeval_gpu0-1-2_backfill_20261028-071401/llama31_70b_float_source_ifeval.json"
QWEN27_ROOT = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
POLL_SECONDS = 300
MEMORY_70B_MIN_MIB = 36 * 1024
MEMORY_QWEN_MIN_MIB = 64 * 1024

state_lock = threading.Lock()
state: dict[str, Any] = {}
queue_root: Path | None = None
report_path: Path | None = None
stamp = ""


def now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def task_row(key: str) -> dict[str, Any]:
    rows = [item for item in state["tasks"] if item["task_key"] == key]
    if len(rows) != 1:
        raise KeyError(f"expected exactly one manifest row for {key}, found {len(rows)}")
    return rows[0]


def report_text() -> str:
    rows = [
        f"| {item['summary']} | {','.join(map(str, item.get('gpu_ids', []))) or '待分配'} | "
        f"{item.get('status', 'pending')} | {item.get('result', item.get('log', ''))} |"
        for item in state.get("tasks", [])
    ]
    return "\n".join([
        f"# 飞书实验缺项补测报告（{stamp}）",
        "",
        "## 实验目的",
        "",
        "补齐飞书文档 revision 1222 中非70B模型的表1与表3空白结果；按用户要求排除所有Llama3.1-70B实验，不重复种子实验。",
        "",
        "## 实验原理",
        "",
        "Qwen系列使用lm-evaluation-harness 0.4.4的六项zero-shot任务等权均分，IFEval使用541条提示的prompt-level strict accuracy。Qwen3.8-27B SPCR先运行打包导出/重载诊断，只有生产门通过才继续完整链；只有通过模型身份、协议和完整性检查的回执用于填表。",
        "",
        "## 实验步骤",
        "",
        "1. 并行补测Qwen3.8-27B AutoRound六任务和IFEval、Qwen3-32B SPCR六任务及锚点/SPCR IFEval。",
        "2. 完成Qwen3.8-27B SPCR重载诊断；仅当生产门通过且GPU 2–5空闲时运行完整修复链。",
        "3. 对通过生产门并生成有效SPCR checkpoint的Qwen3.8-27B执行六任务、IFEval和成对部署测量。",
        "4. Llama3.1-70B锚点、SPCR及部署实验均按用户指示跳过。",
        "5. 只把通过模型身份、评测协议、完整任务数与结果完整性检查的数据写入文档空白单元格。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        "| 文档 | APhqdT2jMo2m2SxaSF9cpBdXnch，revision 1222 |",
        "| 设备 | server 28，8×A100-SXM4-80GB；最多同时使用6张物理卡 |",
        "| 并行 | Qwen27/Qwen32评测使用单卡；Qwen27 SPCR完整链使用GPU计划中预留的4张卡 |",
        "| 评测 | lm-evaluation-harness 0.4.4；Qwen六任务；IFEval 541 prompts；PPL seqlen=2048 |",
        "| CPU线程 | OMP、MKL、OpenBLAS、NumExpr、Rayon及仓库worker均限制为1 |",
        "| 随机性 | 沿用各冻结实验的seed42；不启动seed重复 |",
        "| 范围排除 | Llama3.1-70B量化、修复、质量及部署实验均跳过 |",
        "",
        "## 实验结果与状态",
        "",
        "| 实验 | GPU | 状态 | 结果/日志 |",
        "|---|---:|---|---|",
        *rows,
        "",
        "## 尚未运行的固定协议项",
        "",
        "表H完整SPCR和源重建单步在隔离运行中仍分别超过预注册100秒上限（124秒和115秒），质量字段因此无效。本轮不延长共同时间上限或把超预算结果写入表格；保留空白并报告原始超预算收据。",
        "",
        f"队列状态：{state.get('status', 'running')}；最后更新：{state.get('updated_at', now())}",
        "",
        f"机器状态文件：{queue_root / 'manifest.json'}",
    ])


def save_state() -> None:
    if queue_root is None or report_path is None:
        raise RuntimeError("run paths have not been initialized")
    state["updated_at"] = now()
    write_json(queue_root / "manifest.json", state)
    report_path.write_text(report_text(), encoding="utf-8")


def update_task(key: str, status: str, **fields: Any) -> None:
    with state_lock:
        row = task_row(key)
        row.update({"status": status, **fields, "updated_at": now()})
        save_state()


def note(message: str) -> None:
    queue_root.mkdir(parents=True, exist_ok=True)
    with (queue_root / "dispatcher.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{now()} {message}\n")


def gpu_snapshot() -> tuple[dict[int, dict[str, int | str]], set[int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    result: dict[int, dict[str, int | str]] = {}
    for line in rows.splitlines():
        index, uuid, free, total, utilization = [part.strip() for part in line.split(",")]
        result[int(index)] = {
            "uuid": uuid, "free_mib": int(free), "total_mib": int(total),
            "utilization_percent": int(utilization),
        }
    apps = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True, stderr=subprocess.DEVNULL,
    )
    busy_uuids = {line.strip() for line in apps.splitlines() if line.strip()}
    busy_ids = {index for index, row in result.items() if row["uuid"] in busy_uuids}
    return result, busy_ids


def choose_gpu_plan() -> tuple[list[int], list[int], dict[str, Any]]:
    rows, visible_busy = gpu_snapshot()
    if sorted(rows) != list(range(8)):
        raise RuntimeError(f"server 28 should expose physical GPUs 0..7, got {sorted(rows)}")
    eligible = [
        gpu for gpu in range(8)
        if gpu not in visible_busy and int(rows[gpu]["free_mib"]) >= MEMORY_QWEN_MIN_MIB
    ]
    qwen = [gpu for gpu in (6, 7) if gpu in eligible]
    qwen.extend(gpu for gpu in eligible if gpu not in qwen and len(qwen) < 2)
    if len(qwen) != 2:
        raise RuntimeError(f"need two free GPUs with 64 GiB free for Qwen evaluation; snapshot: {rows}")
    pipeline = [gpu for gpu in (2, 3, 4, 5) if gpu in eligible and gpu not in qwen]
    pipeline.extend(gpu for gpu in eligible if gpu not in qwen and gpu not in pipeline and len(pipeline) < 4)
    if len(pipeline) != 4:
        raise RuntimeError(f"need four free GPUs with 64 GiB free for Qwen27 SPCR; snapshot: {rows}")
    return [], qwen, {
        "visible_gpus": rows,
        "visible_compute_busy_gpus": sorted(visible_busy),
        "qwen_gpu_ids": qwen,
        "qwen27_spcr_pipeline_gpu_ids": pipeline,
        "max_simultaneous_gpu_cards": 6,
    }


def validate_source_reuse() -> dict[str, Any]:
    for path in (SOURCE_MODEL / "config.json", SOURCE_ACCURACY, SOURCE_IFEVAL):
        if not path.is_file():
            raise FileNotFoundError(path)
    accuracy = json.loads(SOURCE_ACCURACY.read_text(encoding="utf-8"))
    if (
        accuracy.get("complete") is not True
        or accuracy.get("lm_eval_version") != "0.4.4"
        or int(accuracy.get("completed_tasks", 0)) != 8
        or len(accuracy.get("task_metrics", {})) != 8
    ):
        raise RuntimeError(f"Llama70 source accuracy receipt is incomplete: {SOURCE_ACCURACY}")
    ifeval = json.loads(SOURCE_IFEVAL.read_text(encoding="utf-8"))
    if (
        ifeval.get("complete") is not True
        or ifeval.get("lm_eval_version") != "0.4.4"
        or int(ifeval.get("num_prompts", 0)) != 541
        or ifeval.get("table_metric") != "prompt_level_strict_acc,none"
    ):
        raise RuntimeError(f"Llama70 source IFEval receipt is incomplete: {SOURCE_IFEVAL}")
    return {
        "model": str(SOURCE_MODEL),
        "accuracy": str(SOURCE_ACCURACY),
        "accuracy_tasks": accuracy.get("tasks", []),
        "ifeval": str(SOURCE_IFEVAL),
        "ifeval_score_percent": ifeval.get("table_score_percent"),
    }


def create_source_reuse_receipt(source: dict[str, Any]) -> tuple[Path, Path]:
    source_queue = LOGS / f"llama31_70b_source_gpu28_{stamp}"
    source_output = RESULTS / f"llama31_70b_source_reuse_receipt_{stamp}"
    if source_queue.exists() or source_output.exists():
        raise FileExistsError(f"refusing to reuse source-receipt paths for {stamp}")
    source_queue.mkdir(parents=True)
    source_output.mkdir(parents=True)
    write_json(source_output / "reuse_manifest.json", {
        "status": "reused_complete_source_evaluation",
        "created_at": now(),
        **source,
        "source_quality_ppl": {
            "wiki_text_2": "reused from the existing Table 1 source row",
            "c4": "reused from the existing Table 1 source row",
        },
    })
    (source_output / "COMPLETED.txt").write_text(
        f"status=complete\nreused_existing_source_results=true\ncompleted_at={now()}\n",
        encoding="utf-8",
    )
    (source_queue / "DISPATCHED.txt").write_text(
        f"status=dispatched\nlabel=llama31_70b_source_reuse_receipt_{stamp}\n"
        f"output={source_output}\nreused_existing_source_results=true\nstarted_at={now()}\n",
        encoding="utf-8",
    )
    (source_queue / "COMPLETED.txt").write_text(
        f"status=complete\noutput={source_output}\ncompleted_at={now()}\n",
        encoding="utf-8",
    )
    return source_queue, source_output


def start_watcher(name: str, script: Path, env_fields: dict[str, str]) -> subprocess.Popen[bytes]:
    log_path = queue_root / f"{name}.log"
    env = os.environ.copy()
    env.update(env_fields)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            ["bash", str(script)], cwd=PROJECT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state["watchers"][name] = {"pid": proc.pid, "log": str(log_path), "status": "running"}
    save_state()
    note(f"started {name} pid={proc.pid}")
    return proc


def parse_receipt(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            result[key] = value
    return result


def wait_for_dispatch(queue: Path, label: str, watcher: subprocess.Popen[bytes]) -> tuple[str, Path | None]:
    while True:
        for marker, status in (("SKIPPED.txt", "skipped"), ("FAILED.txt", "failed")):
            if (queue / marker).is_file():
                note(f"{label} queue ended via {marker}")
                return status, None
        receipt_path = queue / "DISPATCHED.txt"
        if receipt_path.is_file():
            receipt = parse_receipt(receipt_path)
            output = Path(receipt.get("output", ""))
            if not str(output):
                return "failed", None
            return "dispatched", output
        code = watcher.poll()
        if code is not None:
            return "failed", None
        time.sleep(POLL_SECONDS)


def wait_for_output(output: Path, label: str) -> str:
    while True:
        if (output / "COMPLETED.txt").is_file():
            note(f"{label} output completed: {output}")
            return "complete"
        if (output / "FAILED.txt").is_file():
            note(f"{label} output failed: {output}")
            return "failed"
        time.sleep(POLL_SECONDS)


def launch_worker_task(key: str, gpu_ids: list[int]) -> bool:
    task_dir = queue_root / key / "attempt_0"
    status_path = task_dir / "task_status.json"
    log_path = task_dir / "worker.log"
    task_stamp = f"{stamp}_{key}"
    command = [
        str(PYTHON), "-u", str(WORKER), "--task-key", key,
        "--gpu-list", ",".join(map(str, gpu_ids)),
        "--queue-dir", str(queue_root), "--stamp", task_stamp, "--attempt", "0",
    ]
    task_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "PERBLOCK_OS_CPU_COUNT_CAP": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
    })
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    update_task(key, "running", gpu_ids=gpu_ids, pid=proc.pid,
                status_path=str(status_path), log=str(log_path), started_at=now())
    note(f"launched {key} on GPU {gpu_ids}")
    code = proc.wait()
    payload = {}
    if status_path.is_file():
        try:
            payload = json.loads(status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    ok = code == 0 and payload.get("status") == "complete"
    refs = {
        key_name: payload[key_name]
        for key_name in ("accuracy_result", "ifeval_result", "spcr_output", "quality_summary")
        if key_name in payload
    }
    update_task(
        key, "complete" if ok else "failed", gpu_ids=gpu_ids, pid=proc.pid,
        returncode=code, status_path=str(status_path), log=str(log_path),
        result=refs, error=payload.get("error"), completed_at=now() if ok else None,
    )
    return ok


def launch_command(name: str, command: list[str], gpu_ids: list[int], log_path: Path) -> tuple[int, Path]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
        "PERBLOCK_OS_CPU_COUNT_CAP": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command, cwd=PROJECT, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    update_task(name, "running", gpu_ids=gpu_ids, pid=proc.pid, log=str(log_path), started_at=now())
    return proc.wait(), log_path


def run_diagnostic(gpu: int) -> bool:
    diagnostic_stamp = f"{stamp}_qwen27_reload"
    anchor = Path((QWEN27_ROOT / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    output = RESULTS / f"qwen3_8_27b_spcr_reload_diagnostic_{diagnostic_stamp}"
    status_path = queue_root / "qwen3_8_27b_spcr_reload_diagnostic" / "attempt_0/task_status.json"
    log_path = queue_root / "qwen3_8_27b_spcr_reload_diagnostic" / "attempt_0/worker.log"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    command = ["bash", str(QWEN27_RELOAD_DIAGNOSTIC), str(gpu), diagnostic_stamp, str(anchor)]
    update_task("qwen3_8_27b_spcr_reload_diagnostic", "running",
                gpu_ids=[gpu], output=str(output), log=str(log_path), started_at=now())
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command, cwd=PROJECT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
                 "PERBLOCK_OS_CPU_COUNT_CAP": "1", "OMP_NUM_THREADS": "1",
                 "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                 "NUMEXPR_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1"},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    code = proc.wait()
    result_path = output / "preflight/preflight.json"
    result: dict[str, Any] = {}
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    complete = code == 0 and result.get("status") == "diagnostic_complete"
    update_task(
        "qwen3_8_27b_spcr_reload_diagnostic",
        "complete" if complete else "failed",
        gpu_ids=[gpu], pid=proc.pid, output=str(output), log=str(log_path),
        production_gate_passed=result.get("production_gate_passed"),
        checks=result.get("checks", {}), returncode=code, completed_at=now() if complete else None,
    )
    return complete


def qwen27_lane(gpu: int) -> None:
    for key in ("qwen3_8_27b_anchor_accuracy", "qwen3_8_27b_anchor_ifeval"):
        try:
            launch_worker_task(key, [gpu])
        except Exception as exc:
            update_task(key, "failed", gpu_ids=[gpu], error=f"{type(exc).__name__}: {exc}")
    try:
        run_diagnostic(gpu)
    except Exception as exc:
        update_task(
            "qwen3_8_27b_spcr_reload_diagnostic", "failed", gpu_ids=[gpu],
            error=f"{type(exc).__name__}: {exc}",
        )


def qwen32_lane(gpu: int) -> None:
    for key in (
        "qwen3_32b_spcr_six_task_accuracy",
        "qwen3_32b_spcr_ifeval",
        "qwen3_32b_anchor_ifeval",
    ):
        try:
            launch_worker_task(key, [gpu])
        except Exception as exc:
            update_task(key, "failed", gpu_ids=[gpu], error=f"{type(exc).__name__}: {exc}")


def wait_until_gpu_ready(gpu_ids: list[int], minimum_free_mib: int) -> None:
    while True:
        rows, busy = gpu_snapshot()
        if all(gpu not in busy and int(rows[gpu]["free_mib"]) >= minimum_free_mib for gpu in gpu_ids):
            return
        time.sleep(POLL_SECONDS)


def run_qwen27_spcr_if_gate_passes(qwen_gpu: int, llama_spcr_status: str) -> bool:
    row = task_row("qwen3_8_27b_spcr_reload_diagnostic")
    gate = row.get("production_gate_passed") is True
    pipeline_row = task_row("qwen3_8_27b_spcr_pipeline")
    if not gate:
        status_path = queue_root / "qwen3_8_27b_spcr_pipeline/attempt_0/task_status.json"
        status_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(status_path, {
            "task_key": "qwen3_8_27b_spcr_pipeline", "status": "failed",
            "error": "reload diagnostic did not pass the production gate",
            "diagnostic_output": row.get("output"), "production_gate_passed": False,
        })
        update_task(
            "qwen3_8_27b_spcr_pipeline", "failed", status_path=str(status_path),
            error="reload diagnostic did not pass the production gate",
            diagnostic_output=row.get("output"),
        )
        return False

    pipeline_gpus = list(state["gpu_plan"]["qwen27_spcr_pipeline_gpu_ids"])
    update_task(
        "qwen3_8_27b_spcr_pipeline", "waiting_for_gpus",
        gpu_ids=pipeline_gpus, note=f"70B experiments excluded; diagnostic gate passed",
    )
    wait_until_gpu_ready(pipeline_gpus, MEMORY_QWEN_MIN_MIB)
    ok = launch_worker_task("qwen3_8_27b_spcr_pipeline", pipeline_gpus)
    if not ok:
        return False
    status_path = Path(task_row("qwen3_8_27b_spcr_pipeline")["status_path"])
    status = json.loads(status_path.read_text(encoding="utf-8"))
    spcr_output = Path(status["spcr_output"])
    final_model = spcr_output / "quality/quality/final/model"
    summary_path = spcr_output / "quality/result_summary.json"
    if not (final_model / "config.json").is_file() or not summary_path.is_file():
        update_task("qwen3_8_27b_spcr_pipeline", "failed", error="accepted checkpoint or quality summary is missing")
        return False

    acc_stamp = f"{stamp}_qwen27_spcr_acc"
    acc_root = RESULTS / f"qwen3_8_27b_spcr_six_tasks_gpu{qwen_gpu}_{acc_stamp}"
    acc_log = queue_root / "qwen3_8_27b_spcr_six_task_accuracy.log"
    acc_task = "qwen3_8_27b_spcr_six_task_accuracy"
    accuracy_code, _ = launch_command(
        acc_task,
        [str(PYTHON), "-u", str(QWEN27_SPCR_ACCURACY),
         "--gpu", str(qwen_gpu), "--checkpoint", str(final_model),
         "--quality-summary", str(summary_path), "--stamp", acc_stamp],
        [qwen_gpu], acc_log,
    )
    if accuracy_code != 0:
        update_task(acc_task, "failed", gpu_ids=[qwen_gpu], log=str(acc_log), error="SPCR six-task runner failed")
    else:
        result_path = RESULTS / f"qwen3_8_27b_spcr_six_tasks_gpu{qwen_gpu}_{acc_stamp}" / "six_tasks_full.json"
        update_task(acc_task, "complete", gpu_ids=[qwen_gpu], log=str(acc_log),
                    result=str(result_path), completed_at=now())

    ifeval_key = "qwen3_8_27b_spcr_ifeval"
    ifeval_output = RESULTS / f"{ifeval_key}_gpu{qwen_gpu}_backfill_{stamp}"
    ifeval_log = queue_root / f"{ifeval_key}.log"
    ifeval_code, _ = launch_command(
        ifeval_key,
        ["bash", str(IFEV_RUNNER), str(qwen_gpu), ifeval_key,
         "Qwen3.8-27B 完整SPCR模型", str(final_model), str(ifeval_output), "64GiB"],
        [qwen_gpu], ifeval_log,
    )
    if ifeval_code != 0:
        update_task(ifeval_key, "failed", gpu_ids=[qwen_gpu], output=str(ifeval_output),
                    log=str(ifeval_log), returncode=ifeval_code)
    else:
        update_task(ifeval_key, "complete", gpu_ids=[qwen_gpu], output=str(ifeval_output),
                    log=str(ifeval_log), result=str(ifeval_output / f"{ifeval_key}.json"))
    return True


def wait_for_llama70(queue: Path, label: str, watcher: subprocess.Popen[bytes]) -> tuple[str, Path | None]:
    status, output = wait_for_dispatch(queue, label, watcher)
    if status != "dispatched" or output is None:
        update_task(label, status, queue=str(queue))
        return status, None
    update_task(label, "running", output=str(output), queue=str(queue))
    status = wait_for_output(output, label)
    update_task(label, status, output=str(output), queue=str(queue), completed_at=now())
    return status, output


def run_table3_pairs(qwen27_spcr_ok: bool, llama_anchor: Path | None, llama_spcr: Path | None) -> None:
    os.environ["PERBLOCK_EXPERIMENT_STAMP"] = stamp
    os.environ["GAPFILL_FOLLOWUP_QUEUE"] = str(queue_root / "deployment_pairs")
    sys.path.insert(0, str(FOLLOWUP_MODULE.parent))
    module = importlib.import_module("dispatch_gapfill_followups_gpu28_20261027")
    module.SLEEP_SECONDS = POLL_SECONDS
    gpu = int(state["gpu_plan"]["qwen_gpu_ids"][1])

    if qwen27_spcr_ok:
        checkpoint = Path((QWEN27_ROOT / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
        spcr_status = json.loads(
            Path(task_row("qwen3_8_27b_spcr_pipeline")["status_path"]).read_text(encoding="utf-8")
        )
        output = Path(spcr_status["spcr_output"])
        final_model = output / "quality/quality/final/model"
        summary_path = output / "quality/result_summary.json"
        try:
            specs = module.make_pair_specs(
                "Qwen3.8-27B", "table3_qwen3_8_27b",
                checkpoint, final_model, summary_path, expected_bits=4.375985,
            )
            ok = module.run_table3_pair(gpu, "Qwen3.8-27B", "table3_qwen3_8_27b", specs)
            update_task("table3_qwen3_8_27b", "complete" if ok else "failed",
                        gpu_ids=[gpu], result=str(queue_root / "deployment_pairs"),
                        completed_at=now() if ok else None)
        except Exception as exc:
            update_task("table3_qwen3_8_27b", "failed", gpu_ids=[gpu],
                        error=f"{type(exc).__name__}: {exc}")
    else:
        update_task("table3_qwen3_8_27b", "skipped",
                    reason="Qwen27 SPCR did not produce a production-gated accepted checkpoint")

    if llama_anchor is not None and llama_spcr is not None:
        anchor = Path((llama_anchor / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
        final_model = llama_spcr / "quality/quality/final/model"
        summary_path = llama_spcr / "quality/result_summary.json"
        try:
            specs = module.make_pair_specs(
                "Llama3.1-70B-Instruct", "table3_llama31_70b",
                anchor, final_model, summary_path,
            )
            ok = module.run_table3_pair(gpu, "Llama3.1-70B-Instruct", "table3_llama31_70b", specs)
            update_task("table3_llama31_70b", "complete" if ok else "failed",
                        gpu_ids=[gpu], result=str(queue_root / "deployment_pairs"),
                        completed_at=now() if ok else None)
        except Exception as exc:
            update_task("table3_llama31_70b", "failed", gpu_ids=[gpu],
                        error=f"{type(exc).__name__}: {exc}")
    else:
        update_task("table3_llama31_70b", "skipped",
                    reason="Llama70 anchor or SPCR output did not complete")


def main() -> None:
    global state, queue_root, report_path, stamp
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    stamp = args.stamp
    queue_root = LOGS / f"feishu_gapfill_eight_gpu_gpu28_{stamp}"
    report_path = REPORTS / f"feishu_gapfill_eight_gpu_gpu28_{stamp}_实验报告.md"
    if queue_root.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite a previous run for {stamp}")
    if not PYTHON.is_file() or not WORKER.is_file():
        raise FileNotFoundError("server-28 Python or the validated Table 1 worker is missing")
    _, qwen_gpus, gpu_plan = choose_gpu_plan()
    REPORTS.mkdir(parents=True, exist_ok=True)

    queue_root.mkdir(parents=True)
    task_specs = [
        ("llama31_70b_autoround", "Llama3.1-70B AutoRound完整量化与质量评测"),
        ("llama31_70b_spcr", "Llama3.1-70B融合SPCR完整量化与质量评测"),
        ("qwen3_8_27b_anchor_accuracy", "Qwen3.8-27B AutoRound六任务准确率"),
        ("qwen3_8_27b_anchor_ifeval", "Qwen3.8-27B AutoRound IFEval"),
        ("qwen3_8_27b_spcr_reload_diagnostic", "Qwen3.8-27B SPCR打包重载诊断"),
        ("qwen3_8_27b_spcr_pipeline", "Qwen3.8-27B SPCR完整量化链（仅诊断通过后）"),
        ("qwen3_32b_spcr_six_task_accuracy", "Qwen3-32B SPCR六任务准确率"),
        ("qwen3_32b_spcr_ifeval", "Qwen3-32B SPCR IFEval"),
        ("qwen3_32b_anchor_ifeval", "Qwen3-32B AutoRound IFEval"),
        ("qwen3_8_27b_spcr_six_task_accuracy", "Qwen3.8-27B SPCR六任务准确率"),
        ("qwen3_8_27b_spcr_ifeval", "Qwen3.8-27B SPCR IFEval"),
        ("table3_qwen3_8_27b", "Qwen3.8-27B锚点/SPCR成对部署"),
        ("table3_llama31_70b", "Llama3.1-70B锚点/SPCR成对部署"),
    ]
    state = {
        "status": "running",
        "stamp": stamp,
        "document": "APhqdT2jMo2m2SxaSF9cpBdXnch",
        "document_revision": 1222,
        "queue_path": str(queue_root),
        "report_path": str(report_path),
        "started_at": now(),
        "max_simultaneous_gpu_cards": 6,
        "gpu_plan": gpu_plan,
        "watchers": {},
        "tasks": [
            {"task_key": key, "summary": summary, "status": "pending", "gpu_ids": []}
            for key, summary in task_specs
        ],
    }
    save_state()

    update_task(
        "llama31_70b_autoround", "skipped",
        reason="excluded_by_user_instruction", gpu_ids=[],
    )
    update_task(
        "llama31_70b_spcr", "skipped",
        reason="excluded_by_user_instruction", gpu_ids=[],
    )
    update_task(
        "table3_llama31_70b", "skipped",
        reason="excluded_by_user_instruction", gpu_ids=[],
    )

    q27_gpu, q32_gpu = qwen_gpus[1], qwen_gpus[0]
    q27_thread = threading.Thread(target=qwen27_lane, args=(q27_gpu,), name="qwen27-gapfill")
    q32_thread = threading.Thread(target=qwen32_lane, args=(q32_gpu,), name="qwen32-gapfill")
    q27_thread.start()
    q32_thread.start()
    update_task("qwen3_8_27b_spcr_pipeline", "waiting_for_diagnostic",
                gpu_ids=gpu_plan["qwen27_spcr_pipeline_gpu_ids"], queue=str(queue_root))
    for key in (
        "qwen3_8_27b_spcr_six_task_accuracy", "qwen3_8_27b_spcr_ifeval",
        "table3_qwen3_8_27b",
    ):
        update_task(key, "waiting_for_upstream")

    q27_thread.join()
    q32_thread.join()

    anchor_status = spcr_status = "skipped_by_user_scope"
    anchor_output = spcr_output = None
    diagnostic_row = task_row("qwen3_8_27b_spcr_reload_diagnostic")
    qwen27_spcr_ok = False
    if diagnostic_row.get("production_gate_passed") is True:
        qwen27_spcr_ok = run_qwen27_spcr_if_gate_passes(q27_gpu, spcr_status)
    else:
        run_qwen27_spcr_if_gate_passes(q27_gpu, spcr_status)

    run_table3_pairs(
        qwen27_spcr_ok,
        anchor_output if anchor_status == "complete" else None,
        spcr_output if spcr_status == "complete" else None,
    )
    with state_lock:
        statuses = [item.get("status") for item in state["tasks"]]
        state["status"] = "complete" if all(status in {"complete", "skipped"} for status in statuses) else "partial"
        state["completed_at"] = now()
        save_state()
    marker = "COMPLETED.txt" if state["status"] == "complete" else "PARTIAL.txt"
    (queue_root / marker).write_text(
        f"status={state['status']}\ncompleted_at={state['completed_at']}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if queue_root is not None and state:
            state["status"] = "failed"
            state["fatal_error"] = f"{type(exc).__name__}: {exc}"
            state["failed_at"] = now()
            save_state()
            (queue_root / "FAILED.txt").write_text(
                f"status=failed\nerror={type(exc).__name__}: {exc}\nfailed_at={now()}\n",
                encoding="utf-8",
            )
        raise
