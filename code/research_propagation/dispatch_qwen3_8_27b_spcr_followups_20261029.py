#!/usr/bin/env python3
"""Run the three Qwen3.8-27B SPCR follow-ups after the gated E13 pipeline."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
UPSTREAM_STAMP = os.environ.get("PERBLOCK_SPCR_UPSTREAM_STAMP", "20261029-181746")
FOLLOWUP_STAMP = os.environ.get(
    "PERBLOCK_SPCR_FOLLOWUP_STAMP",
    datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"),
)
UPSTREAM_MANIFEST = RESULTS / "logs" / f"qwen3_8_27b_spcr_after_midctx_preflight_{UPSTREAM_STAMP}" / "manifest.json"
QUEUE = RESULTS / "logs" / f"qwen3_8_27b_spcr_followups_{FOLLOWUP_STAMP}"
REPORT = PROJECT / "report" / f"qwen3_8_27b_spcr_followups_{FOLLOWUP_STAMP}_实验进度报告.md"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
SPCR_ACCURACY_RUNNER = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_six_tasks_gpu28_20261027.py"
MIN_FREE_MIB = 64 * 1024
MAX_ACTIVE_GPU_CARDS = 6
POLL_SECONDS = 300
IFEVAL_KEY = "qwen3_8_27b_spcr_ifeval"
TABLE3_KEY = "Qwen3.8-27B_deployment_pair"

os.environ["PERBLOCK_EXPERIMENT_STAMP"] = UPSTREAM_STAMP
os.environ["GAPFILL_FOLLOWUP_QUEUE"] = str(QUEUE)
sys.path.insert(0, str(PROJECT / "code/research_propagation"))
import dispatch_gapfill_followups_gpu28_20261027 as follow  # noqa: E402

follow.FOLLOWUP_QUEUE = QUEUE
follow.SLEEP_SECONDS = POLL_SECONDS
follow.MAX_ACTIVE_GPU_CARDS = MAX_ACTIVE_GPU_CARDS
follow.state = {
    "status": "waiting_for_pipeline",
    "started_at": datetime.now().astimezone().isoformat(),
    "upstream_manifest": str(UPSTREAM_MANIFEST),
    "allowed_gpus": list(range(8)),
    "max_active_gpu_cards": MAX_ACTIVE_GPU_CARDS,
    "max_concurrent_experiment_lanes": MAX_ACTIVE_GPU_CARDS,
    "excluded": ["Llama3.1-70B-Instruct", "seed repeats"],
    "tasks": {
        IFEVAL_KEY: {"status": "waiting_for_pipeline"},
        TABLE3_KEY: {"status": "waiting_for_pipeline"},
    },
}

allocation_lock = threading.Lock()
report_lock = threading.Lock()
allocated_gpus: set[int] = set()


def now() -> str:
    return datetime.now().astimezone().isoformat()


def checkpoint_is_complete(checkpoint: Path) -> bool:
    config = checkpoint / "config.json"
    index = checkpoint / "model.safetensors.index.json"
    if not config.is_file() or not index.is_file():
        return False
    try:
        payload = json.loads(index.read_text(encoding="utf-8"))
        shards = set((payload.get("weight_map") or {}).values())
        return bool(shards) and all(
            (checkpoint / shard).is_file() and (checkpoint / shard).stat().st_size > 0
            for shard in shards
        )
    except (OSError, json.JSONDecodeError, TypeError):
        return False


def report_text() -> str:
    with follow.state_lock:
        state = json.loads(json.dumps(follow.state, ensure_ascii=False))
    rows = [
        f"| {key} | {item.get('status')} | {item.get('gpu', '待分配')} | {item.get('output', item.get('result', ''))} |"
        for key, item in state.get("tasks", {}).items()
    ]
    return "\n".join([
        f"# Qwen3.8-27B SPCR 后续评测（{FOLLOWUP_STAMP}）", "",
        "## 实验目的", "",
        "量化链产生通过质量验收的 Qwen3.8-27B SPCR-E13 checkpoint 后，补齐飞书表1的六任务和 IFEval 结果，以及表3的 AutoRound/SPCR 配对部署指标。", "",
        "## 实验原理", "",
        "六任务评测遵循 lm-evaluation-harness 0.4.4 的固定 zero-shot 任务集合；IFEval 独立使用固定 541 条提示和 prompt-level strict accuracy；部署测量复用仓库的配对 runner。所有后续评测读取同一个已冻结 SPCR checkpoint，不重新量化，不做种子重复。", "",
        "## 实验步骤", "",
        "1. 核验已冻结的 Qwen3.8-27B SPCR 最终 checkpoint；在不超过六卡的前提下，先用空闲 GPU 并行运行独立 IFEval。",
        "2. 等待上游流水线生成完整六任务质量回执、接受块和有效位宽；IFEval 不修改 checkpoint。",
        "3. 上游质量门通过后运行 AutoRound/SPCR Table 3 配对测量，并复用已完成 IFEval 回执，避免重复评测。",
        "4. 保存 IFEval、部署测量、完整结果 JSON 和时间戳报告；只将完整且协议匹配的结果交给文档回填器。", "",
        "## 实验配置", "", "| 项目 | 配置 |", "|---|---|",
        "| 模型 | Qwen3.8-27B AutoRound W3A16/G128 anchor 与融合 SPCR-E13 checkpoint |",
        "| 六任务 | ARC-C、ARC-E、HellaSwag、LAMBADA OpenAI、PIQA、WinoGrande；lm-eval 0.4.4；由上游质量流水线评测 |",
        "| IFEval | 541 prompts；prompt-level strict accuracy；独立于六任务均分 |",
        "| 部署 | A100-SXM4-80GB；batch=1；输入2048；生成128；配对测量 runner |",
        "| 资源 | server 28；最多同时占用 6 张物理 GPU；每个评测独占一张有至少64 GiB空闲显存的卡 |",
        "| 随机性 | 固定已冻结 seed42 checkpoint；不做 seed repeats |",
        "| 排除 | Llama3.1-70B 及其所有实验 |", "",
        "## 实验结果与状态", "", "| 任务 | 状态 | GPU | 输出 |", "|---|---|---:|---|", *rows, "",
        f"上游调度回执：`{UPSTREAM_MANIFEST}`。更新时间：{state.get('updated_at', now())}。", "",
    ])


def save() -> None:
    with report_lock:
        QUEUE.mkdir(parents=True, exist_ok=True)
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        follow.save_state()
        temporary = REPORT.with_suffix(REPORT.suffix + ".tmp")
        temporary.write_text(report_text(), encoding="utf-8")
        temporary.replace(REPORT)


def mark(name: str, status: str, **fields: Any) -> None:
    follow.mark(name, status, **fields)
    save()


def wait_for_pipeline() -> tuple[dict[str, Any], Path] | None:
    last_status: str | None = None
    while True:
        if UPSTREAM_MANIFEST.is_file():
            try:
                upstream = follow.read_json(UPSTREAM_MANIFEST)
            except (OSError, json.JSONDecodeError):
                upstream = {}
            status = str(upstream.get("status", "unknown"))
            if status != last_status:
                follow.note(f"upstream pipeline status: {status}")
                last_status = status
            if status in {"completed", "failed"}:
                if status != "completed" or upstream.get("pipeline_exit_code") != 0:
                    follow.state["status"] = "upstream_failed"
                    follow.state["upstream"] = upstream
                    for key in follow.state["tasks"]:
                        follow.state["tasks"][key] = {"status": "skipped", "reason": "SPCR pipeline did not complete"}
                    save()
                    (QUEUE / "UPSTREAM_FAILED.txt").write_text(
                        f"status=failed\nupstream_status={status}\nexit_code={upstream.get('pipeline_exit_code')}\n",
                        encoding="utf-8",
                    )
                    return None
                expected = RESULTS / f"qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_{UPSTREAM_STAMP}"
                candidates = [Path(item) for item in upstream.get("pipeline_outputs", [])]
                candidates.insert(0, expected)
                for candidate in candidates:
                    summary = candidate / "quality/result_summary.json"
                    checkpoint = candidate / "quality/quality/final/model"
                    six_tasks = candidate / "quality/quality/final/six_tasks_full.json"
                    if (
                        (candidate / "COMPLETED.txt").is_file()
                        and summary.is_file()
                        and six_tasks.is_file()
                        and (checkpoint / "config.json").is_file()
                    ):
                        payload = follow.read_json(summary)
                        accepted = payload.get("accepted_blocks")
                        if (
                            payload.get("status") == "complete"
                            and payload.get("six_task_macro") is not None
                            and isinstance(accepted, list)
                            and accepted
                        ):
                            follow.state["upstream"] = {
                                "status": status,
                                "pipeline_output": str(candidate),
                                "checkpoint": str(checkpoint),
                                "quality_summary": str(summary),
                                "six_task_results": str(six_tasks),
                                "six_task_macro": payload.get("six_task_macro"),
                                "accepted_blocks": accepted,
                            }
                            follow.state["status"] = "waiting_for_gpu_capacity"
                            save()
                            return payload, candidate
                follow.state["status"] = "upstream_invalid"
                follow.state["upstream"] = upstream
                save()
                (QUEUE / "UPSTREAM_INVALID.txt").write_text(
                    "status=failed\nreason=completed dispatcher manifest without a valid accepted checkpoint\n",
                    encoding="utf-8",
                )
                return None
        time.sleep(POLL_SECONDS)


def reserve_gpu(task: str) -> int:
    while True:
        by_index, busy = follow.gpu_snapshot()
        with allocation_lock:
            with follow.gpu_reservation_lock:
                occupied = busy | set(follow.reserved_gpu_ids) | allocated_gpus
            available = sorted(
                gpu for gpu, (_uuid, free_mib) in by_index.items()
                if gpu not in occupied and free_mib >= MIN_FREE_MIB
            )
            if available and len(occupied) < MAX_ACTIVE_GPU_CARDS:
                gpu = available[0]
                allocated_gpus.add(gpu)
                follow.note(f"reserved GPU {gpu} for {task}; occupied before launch={sorted(occupied)}")
                return gpu
        time.sleep(POLL_SECONDS)


def launch_task(name: str, runner: Callable[[int], bool]) -> None:
    mark(name, "waiting_for_gpu_capacity")
    gpu = reserve_gpu(name)
    mark(name, "gpu_reserved", gpu=gpu)
    try:
        ok = runner(gpu)
        with follow.state_lock:
            current = follow.state["tasks"].get(name, {}).copy()
        if not current.get("status") in {"complete", "failed"}:
            mark(name, "complete" if ok else "failed", gpu=gpu)
        elif current.get("status") == "failed" and ok:
            mark(name, "complete", gpu=gpu)
    except Exception as exc:
        mark(name, "failed", gpu=gpu, error=f"{type(exc).__name__}: {exc}")
    finally:
        with allocation_lock:
            allocated_gpus.discard(gpu)


def ifeval_runner(checkpoint: Path) -> Callable[[int], bool]:
    def run(gpu: int) -> bool:
        return follow.run_ifeval(gpu, IFEVAL_KEY, "Qwen3.8-27B 完整SPCR模型", checkpoint)
    return run


def table3_runner(specs: list[dict[str, Any]]) -> Callable[[int], bool]:
    def run(gpu: int) -> bool:
        return follow.run_table3_pair(gpu, "Qwen3.8-27B", "table3_qwen3_8_27b", specs)
    return run


def main() -> int:
    if QUEUE.exists():
        manifest = QUEUE / "manifest.json"
        if not manifest.is_file():
            raise FileExistsError(f"follow-up queue exists without a resumable manifest: {QUEUE}")
        previous = follow.read_json(manifest)
        if previous.get("status") != "waiting_for_pipeline":
            raise RuntimeError(f"follow-up queue is not resumable: {previous.get('status')}")
        if previous.get("upstream_manifest") != str(UPSTREAM_MANIFEST):
            raise RuntimeError("follow-up queue points to a different upstream pipeline")
        follow.state = previous
        follow.note("resuming waiting queue to run the independent SPCR IFEval early")
    else:
        QUEUE.mkdir(parents=True)
    save()

    # IFEval consumes the frozen final checkpoint but is independent of the
    # six-task quality aggregation. Start it on the spare card while the
    # upstream pipeline finishes its long six-task evaluation.
    early_checkpoint = (
        RESULTS / "qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_20261029-201251"
        / "quality/quality/final/model"
    )
    early_ifeval_thread: threading.Thread | None = None
    if checkpoint_is_complete(early_checkpoint):
        follow.note(f"starting independent IFEval on frozen checkpoint: {early_checkpoint}")
        early_ifeval_thread = threading.Thread(
            target=launch_task,
            args=(IFEVAL_KEY, ifeval_runner(early_checkpoint)),
            name="qwen27-spcr-ifeval-early",
        )
        early_ifeval_thread.start()
    else:
        follow.note("final checkpoint is not complete yet; IFEval will start after upstream validation")

    upstream = wait_for_pipeline()
    if upstream is None:
        if early_ifeval_thread is not None:
            early_ifeval_thread.join()
        with follow.state_lock:
            task = follow.state["tasks"].get(IFEVAL_KEY, {})
            if task.get("status") == "complete":
                task["status"] = "unusable_upstream_failed"
                task["reason"] = "IFEval finished, but upstream did not produce an accepted complete SPCR checkpoint"
                follow.state["tasks"][IFEVAL_KEY] = task
            follow.state["status"] = "upstream_failed"
        save()
        (QUEUE / "UPSTREAM_FAILED.txt").write_text(
            "status=failed\nreason=SPCR pipeline did not complete\n", encoding="utf-8"
        )
        return 1
    quality, pipeline_root = upstream
    summary = pipeline_root / "quality/result_summary.json"
    checkpoint = pipeline_root / "quality/quality/final/model"
    anchor_file = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458/checkpoint_path.txt"
    anchor = Path(anchor_file.read_text(encoding="utf-8").strip())
    if not (anchor / "config.json").is_file():
        raise FileNotFoundError(f"Qwen3.8-27B AutoRound checkpoint is missing: {anchor}")
    specs = follow.make_pair_specs(
        "Qwen3.8-27B", "table3_qwen3_8_27b", anchor, checkpoint,
        summary, expected_bits=4.375985,
    )

    deployment_thread = threading.Thread(
        target=launch_task,
        args=(TABLE3_KEY, table3_runner(specs)),
        name="qwen27-spcr-table3",
    )
    deployment_thread.start()
    if early_ifeval_thread is not None:
        early_ifeval_thread.join()
        with follow.state_lock:
            early_status = follow.state["tasks"].get(IFEVAL_KEY, {}).get("status")
        if early_status != "complete":
            follow.note(f"early IFEval ended as {early_status}; retrying after upstream validation")
            launch_task(IFEVAL_KEY, ifeval_runner(checkpoint))
    else:
        launch_task(IFEVAL_KEY, ifeval_runner(checkpoint))
    deployment_thread.join()

    with follow.state_lock:
        statuses = [item.get("status") for item in follow.state["tasks"].values()]
        follow.state["status"] = "complete" if all(status == "complete" for status in statuses) else "partial"
        follow.state["completed_at"] = now()
    save()
    marker = "COMPLETED.txt" if follow.state["status"] == "complete" else "PARTIAL.txt"
    (QUEUE / marker).write_text(
        f"status={follow.state['status']}\ncompleted_at={follow.state['completed_at']}\n",
        encoding="utf-8",
    )
    return 0 if follow.state["status"] == "complete" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        QUEUE.mkdir(parents=True, exist_ok=True)
        follow.note(f"follow-up dispatcher failed: {type(error).__name__}: {error}")
        (QUEUE / "FAILED.txt").write_text(
            f"status=failed\nerror={type(error).__name__}: {error}\nfailed_at={now()}\n",
            encoding="utf-8",
        )
        raise
