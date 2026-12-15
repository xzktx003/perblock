#!/usr/bin/env python3
"""Use four free server-28 GPUs for the pending Qwen IFEval/diagnostic rows."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021"
IFEV_RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
DIAGNOSTIC_RUNNER = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_reload_diagnostic_20261029.sh"
MAX_ACTIVE_CARDS = 6
MIN_FREE_MIB = 64 * 1024


def now() -> str:
    return datetime.now().astimezone().isoformat()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def gpu_snapshot() -> tuple[dict[int, dict[str, int | str]], set[int]]:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus: dict[int, dict[str, int | str]] = {}
    uuid_to_index: dict[str, int] = {}
    for line in rows.splitlines():
        index, uuid, free, total = (part.strip() for part in line.split(","))
        gpu = int(index)
        gpus[gpu] = {"uuid": uuid, "free_mib": int(free), "total_mib": int(total)}
        uuid_to_index[uuid] = gpu
    app_rows = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    busy = {uuid_to_index[line.strip()] for line in app_rows.splitlines() if line.strip() in uuid_to_index}
    return gpus, busy


def task_specs(stamp: str, parent_stamp: str) -> list[dict[str, Any]]:
    qwen27_root = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
    qwen27_anchor = Path((qwen27_root / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    qwen32_root = PROJECT / "code/research_propagation/results"
    qwen32_anchor = qwen32_root / "qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
    qwen32_spcr = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/model"
    specs = [
        {
            "task_key": "qwen3_8_27b_anchor_ifeval",
            "gpu": 2,
            "condition": "Qwen3.8-27B AutoRound完整量化锚点",
            "model": qwen27_anchor,
            "output": RESULTS / f"qwen3_8_27b_anchor_ifeval_gpu2_backfill_{stamp}_parallel",
        },
        {
            "task_key": "qwen3_32b_spcr_ifeval",
            "gpu": 3,
            "condition": "Qwen3-32B 完整SPCR模型",
            "model": qwen32_spcr,
            "output": RESULTS / f"qwen3_32b_spcr_ifeval_gpu3_backfill_{stamp}_parallel",
        },
        {
            "task_key": "qwen3_32b_anchor_ifeval",
            "gpu": 4,
            "condition": "Qwen3-32B AutoRound完整量化锚点",
            "model": qwen32_anchor,
            "output": RESULTS / f"qwen3_32b_anchor_ifeval_gpu4_backfill_{stamp}_parallel",
        },
        {
            "task_key": "qwen3_8_27b_spcr_reload_diagnostic",
            "gpu": 5,
            "condition": "Qwen3.8-27B SPCR打包重载诊断",
            "model": qwen27_anchor,
            "output": RESULTS / f"qwen3_8_27b_spcr_reload_diagnostic_{parent_stamp}_qwen27_reload",
            "diagnostic_stamp": f"{parent_stamp}_qwen27_reload",
        },
    ]
    for item in specs:
        if not (Path(item["model"]) / "config.json").is_file():
            raise FileNotFoundError(Path(item["model"]) / "config.json")
    return specs


def report_text(state: dict[str, Any]) -> str:
    rows = []
    for task in state["tasks"]:
        evidence = task.get("result") or task.get("output") or task.get("log", "")
        if task.get("production_gate_passed") is not None:
            evidence = f"production_gate_passed={task['production_gate_passed']}; {evidence}"
        rows.append(f"| {task['task_key']} | {task['gpu']} | {task['status']} | {evidence} |")
    return "\n".join([
        f"# 非70B补充实验并行报告（{state['stamp']}）",
        "",
        "## 实验目的",
        "",
        "补齐飞书论文表1中Qwen3.8-27B锚点、Qwen3-32B锚点/SPCR的IFEval空项，并完成Qwen3.8-27B SPCR流水线所需的打包重载工程诊断。Llama3.1-70B实验按用户要求排除。",
        "",
        "## 实验原理",
        "",
        "IFEval按固定541条提示、lm-evaluation-harness 0.4.4及prompt-level strict accuracy协议运行；Qwen3.8-27B启用think模板并过滤首个</think>之前的推理文本，其余Qwen模型关闭think。重载诊断对同一冻结Qwen3.8-27B源、文本校准状态与AutoRound锚点进行短序列打包导出/重载检查，仅作为SPCR生产流水线的工程门控，不作为质量结果。",
        "",
        "## 实验步骤",
        "",
        "1. 核验四个任务的冻结checkpoint和输出目录，避免与已有完整回执冲突。",
        "2. 确认GPU 2–5各有至少64 GiB空闲，且连同GPU 6、7上的当前Qwen任务不超过六张活跃卡。",
        "3. 并行运行三个IFEval评测和一个Qwen3.8-27B重载诊断；每项使用独立GPU、日志和结果目录。",
        "4. 仅在541条样本完整、协议与checkpoint指纹校验通过后将IFEval结果作为表格候选；诊断仅按production gate记录。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        f"| GPU服务器 | 28；本批使用物理GPU 2、3、4、5；同时活跃GPU上限6 |",
        "| IFEval工具 | 仓库评测脚本、lm-evaluation-harness 0.4.4；541条提示；batch=16；逐任务模板规则见输出config.txt |",
        "| 线程限制 | OMP/MKL/OpenBLAS/NumExpr/Rayon及评测worker均限制为1 |",
        "| 诊断配置 | Qwen3.8-27B；64层、851个语言张量；seqlen=128；工程门控，不作为论文质量结论 |",
        f"| 原主队列 | {state['parent_queue']} |",
        "",
        "## 实验结果与状态",
        "",
        "| 任务 | GPU | 状态 | 回执/日志 |",
        "|---|---:|---|---|",
        *rows,
        "",
        f"队列状态：{state['status']}；更新时间：{state.get('updated_at', now())}",
        "",
    ])


def save(state: dict[str, Any], manifest: Path, report: Path) -> None:
    state["updated_at"] = now()
    write_json(manifest, state)
    report.write_text(report_text(state), encoding="utf-8")


def wait_for_capacity(specs: list[dict[str, Any]], state: dict[str, Any], manifest: Path, report: Path) -> None:
    target = {int(item["gpu"]) for item in specs}
    last_wait = None
    while True:
        rows, busy = gpu_snapshot()
        eligible = (
            target.issubset(rows)
            and not (target & busy)
            and len(busy) + len(target) <= MAX_ACTIVE_CARDS
            and all(int(rows[gpu]["free_mib"]) >= MIN_FREE_MIB for gpu in target)
        )
        if eligible:
            return
        reason = {"busy_gpus": sorted(busy), "free_mib": {gpu: rows[gpu]["free_mib"] for gpu in sorted(target)}}
        if reason != last_wait:
            state["capacity_wait"] = reason
            save(state, manifest, report)
            last_wait = reason
        time.sleep(300)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--parent-stamp", default="20261029-093637")
    args = parser.parse_args()

    queue = RESULTS / "logs" / f"parallel_non70b_gapfill_gpu28_{args.stamp}"
    manifest_path = queue / "manifest.json"
    report_path = PROJECT / "report" / f"parallel_non70b_gapfill_gpu28_{args.stamp}_实验报告.md"
    if queue.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite run {args.stamp}")
    queue.mkdir(parents=True)
    parent_queue = RESULTS / "logs" / f"feishu_gapfill_eight_gpu_gpu28_{args.parent_stamp}"
    if not (parent_queue / "manifest.json").is_file():
        raise FileNotFoundError(parent_queue / "manifest.json")

    specs = task_specs(args.stamp, args.parent_stamp)
    state: dict[str, Any] = {
        "status": "waiting_for_capacity",
        "stamp": args.stamp,
        "parent_stamp": args.parent_stamp,
        "parent_queue": str(parent_queue),
        "started_at": now(),
        "max_simultaneous_gpu_cards": MAX_ACTIVE_CARDS,
        "minimum_free_mib_per_gpu": MIN_FREE_MIB,
        "tasks": [
            {
                "task_key": item["task_key"], "gpu": item["gpu"],
                "model": str(item["model"]), "output": str(item["output"]),
                "status": "pending",
            }
            for item in specs
        ],
    }
    save(state, manifest_path, report_path)
    wait_for_capacity(specs, state, manifest_path, report_path)
    state["status"] = "running"
    state.pop("capacity_wait", None)
    save(state, manifest_path, report_path)

    processes: list[tuple[dict[str, Any], subprocess.Popen[bytes]]] = []
    runtime_env = os.environ.copy()
    runtime_env.update({
        "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_ENABLE_PARALLEL_LOADING": "false", "HF_PARALLEL_LOADING_WORKERS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PERBLOCK_OS_CPU_COUNT_CAP": "1",
        "PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS": "1", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    })
    for spec, task in zip(specs, state["tasks"], strict=True):
        log_path = queue / f"{spec['task_key']}.log"
        if spec["task_key"] == "qwen3_8_27b_spcr_reload_diagnostic":
            command = [
                "bash", str(DIAGNOSTIC_RUNNER), str(spec["gpu"]),
                spec["diagnostic_stamp"], str(spec["model"]),
            ]
        else:
            command = [
                "bash", str(IFEV_RUNNER), str(spec["gpu"]), spec["task_key"],
                spec["condition"], str(spec["model"]), str(spec["output"]), "64GiB",
            ]
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=PROJECT, env=runtime_env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        task.update({"status": "running", "pid": process.pid, "log": str(log_path), "started_at": now()})
        task["command"] = command
        save(state, manifest_path, report_path)
        processes.append((spec, process))

    all_ok = True
    for spec, process in processes:
        task = next(item for item in state["tasks"] if item["task_key"] == spec["task_key"])
        code = process.wait()
        task["returncode"] = code
        task["finished_at"] = now()
        if spec["task_key"] == "qwen3_8_27b_spcr_reload_diagnostic":
            result_path = Path(spec["output"]) / "preflight/preflight.json"
            completed_path = Path(spec["output"]) / "COMPLETED.txt"
            try:
                result = read_json(result_path)
                ok = code == 0 and result.get("status") == "diagnostic_complete" and completed_path.is_file()
                task["production_gate_passed"] = result.get("production_gate_passed")
                task["result"] = str(result_path)
            except (OSError, json.JSONDecodeError):
                ok = False
        else:
            try:
                sys.path.insert(0, str(PROJECT / "code/research_propagation"))
                import run_table1_missing_chain_20261027 as validator

                ok = (
                    code == 0
                    and (Path(spec["output"]) / "COMPLETED.txt").is_file()
                    and validator.valid_ifeval_result(
                        spec["task_key"], spec["condition"], Path(spec["model"]),
                        Path(spec["output"]) / f"{spec['task_key']}.json",
                    )
                )
                task["result"] = str(Path(spec["output"]) / f"{spec['task_key']}.json")
            except (OSError, json.JSONDecodeError, ImportError, ValueError, TypeError):
                ok = False
        task["status"] = "complete" if ok else "failed"
        if not ok:
            task["error"] = f"runner returned {code} or the frozen receipt failed validation"
            all_ok = False
        save(state, manifest_path, report_path)

    state["status"] = "complete" if all_ok else "partial"
    state["completed_at"] = now()
    save(state, manifest_path, report_path)
    marker = "COMPLETED.txt" if all_ok else "PARTIAL.txt"
    (queue / marker).write_text(f"status={state['status']}\ncompleted_at={state['completed_at']}\n", encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
