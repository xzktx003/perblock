#!/usr/bin/env python3
"""Wait for six-card-safe capacity, then run the three-card Qwen3.8-27B SPCR pipeline."""
from __future__ import annotations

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
STAMP = os.environ.get("PERBLOCK_SPCR_STAMP", datetime.now().astimezone().strftime("%Y%m%d-%H%M%S"))
PREFLIGHT_STAMP = "20261029-181746"
DIAGNOSTIC_STAMP = "20261029-181120"
PIPELINE = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_e13_pipeline_20261024.sh"
PREFLIGHT = RESULTS / f"qwen3_8_27b_spcr_adapter_preflight_midctx_{PREFLIGHT_STAMP}/preflight/preflight.json"
DIAGNOSTIC = RESULTS / f"qwen3_8_27b_spcr_reload_midctx_diagnostic_{DIAGNOSTIC_STAMP}/preflight/preflight.json"
ANCHOR_ROOT = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
MIN_FREE_MIB = 78 * 1024
MAX_ACTIVE_CARDS = 6
PIPELINE_CARDS = 3
CHECK_INTERVAL_SECONDS = 600
REUSE_SELECTOR_STAMP = os.environ.get("PERBLOCK_SPCR_SELECTOR_REUSE_STAMP", "20261029-195342")


def now() -> str:
    return datetime.now().astimezone().isoformat()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def nvidia_snapshot() -> tuple[dict[int, dict[str, int | str]], set[int]]:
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
    app_gpus = {uuid_to_index[row.strip()] for row in app_rows.splitlines() if row.strip() in uuid_to_index}
    return gpus, app_gpus


def validate_preflights() -> tuple[dict[str, Any], dict[str, Any], Path]:
    diagnostic = json.loads(DIAGNOSTIC.read_text(encoding="utf-8"))
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if diagnostic.get("status") != "diagnostic_complete" or diagnostic.get("production_gate_passed") is not True:
        raise ValueError("256-token packed-reload diagnostic did not pass")
    if diagnostic.get("config", {}).get("seqlen") != 256:
        raise ValueError("packed-reload diagnostic sequence length is not 256")
    if diagnostic.get("checks", {}).get("modulewise_reload_diagnostics", {}).get("coverage_fraction") != 1.0:
        raise ValueError("packed-reload diagnostic module coverage is incomplete")
    if preflight.get("status") != "passed" or preflight.get("config", {}).get("seqlen") != 256:
        raise ValueError("official 256-token adapter preflight did not pass")

    checkpoint_file = ANCHOR_ROOT / "checkpoint_path.txt"
    anchor = Path(checkpoint_file.read_text(encoding="utf-8").strip())
    if not (anchor / "config.json").is_file() or not PIPELINE.is_file():
        raise FileNotFoundError("Qwen3.8-27B anchor or SPCR pipeline is missing")
    if not Path(diagnostic.get("report", "")).is_file():
        raise FileNotFoundError("diagnostic report receipt is missing")
    return diagnostic, preflight, anchor


def report_text(state: dict[str, Any]) -> str:
    snapshot = state.get("capacity_snapshot", {})
    gpu_list = ",".join(str(gpu) for gpu in state.get("selected_gpus", [])) or "等待资源"
    output_paths = state.get("pipeline_outputs", [])
    lines = [
        f"# Qwen3.8-27B SPCR 配对实验调度报告（{STAMP}）",
        "",
        "## 实验目的",
        "",
        "完成 Qwen3.8-27B AutoRound 锚点对应的 SPCR-E13 主表实验；Llama3.1-70B 实验按用户要求排除。",
        "",
        "## 实验原理",
        "",
        "使用通过 256-token 正式适配预检的 Qwen3.8-27B checkpoint，运行固定候选预算的 SPCR-E13 流程；完整质量指标只由流水线最终评测产生。",
        "",
        "## 实验步骤",
        "",
        "1. 校验逐模块打包重载诊断与正式适配预检均在 256-token 条件下通过。",
        "2. 每 10 分钟读取 GPU 显存与计算进程；把容器外不可见但占显存的 GPU 也计入并发限制。",
        "3. 仅在三张卡各有至少 78 GiB 空闲且启动后总占卡数不超过 6 时启动 Qwen3.8-27B SPCR-E13 流水线；source 在 1 卡上缓存训练折目标后卸载至 CPU，再将量化 anchor 分片到全部 3 卡。",
        "4. 保存完整日志、流水线结果和报告；不运行重复种子实验。",
        "",
        "## 实验配置",
        "",
        "| 项目 | 配置 |",
        "|---|---|",
        "| 模型 | Qwen3.8-27B；AutoRound W3A16/G128 锚点 |",
        "| 适配预检 | 256 tokens；64 层；851 个语言张量；单卡 |",
        "| SPCR 流水线 | E13；固定预算；校准序列长度 2048 |",
        f"| GPU | {gpu_list}；单次最多 6 张卡 |",
        f"| 容量状态 | busy={snapshot.get('busy_gpus', [])}；空闲显存={snapshot.get('free_mib', {})} MiB |",
        f"| AutoRound 锚点 | `{state.get('anchor', '')}` |",
        f"| 输出目录 | `{state.get('pipeline_log', '')}` |",
        "",
        "## 实验结果",
        "",
        f"- 调度状态：`{state.get('status')}`。",
        f"- 预检：逐模块重载门控 `production_gate_passed={state.get('diagnostic_gate_passed')}`；正式适配预检 `{state.get('adapter_preflight_status')}`。",
        f"- 流水线退出码：`{state.get('pipeline_exit_code', '尚未启动')}`。",
        f"- 结果目录：{', '.join(f'`{path}`' for path in output_paths) if output_paths else '尚未生成质量结果。'}",
        "",
        f"更新时间：{state.get('updated_at', now())}",
        "",
    ]
    return "\n".join(lines)


def save(state: dict[str, Any], manifest: Path, report: Path) -> None:
    state["updated_at"] = now()
    write_json(manifest, state)
    report.write_text(report_text(state), encoding="utf-8")


def main() -> int:
    diagnostic, preflight, anchor = validate_preflights()
    queue = RESULTS / "logs" / f"qwen3_8_27b_spcr_after_midctx_preflight_{STAMP}"
    manifest = queue / "manifest.json"
    report = PROJECT / "report" / f"qwen3_8_27b_spcr_after_midctx_preflight_{STAMP}_实验报告.md"
    log_path = queue / "pipeline.log"
    if queue.exists() or report.exists():
        if not manifest.is_file():
            raise FileExistsError(f"refusing to overwrite dispatch record for {STAMP}")
        state = json.loads(manifest.read_text(encoding="utf-8"))
        if state.get("status") != "waiting_for_capacity" or state.get("pipeline_pid"):
            raise RuntimeError(f"dispatch is no longer safely resumable: {state.get('status')}")
    else:
        state = {}
    queue.mkdir(parents=True, exist_ok=True)

    state.update({
        "status": "waiting_for_capacity",
        "stamp": STAMP,
        "started_at": state.get("started_at", now()),
        "max_simultaneous_gpu_cards": MAX_ACTIVE_CARDS,
        "pipeline_gpu_cards": PIPELINE_CARDS,
        "source_offload_before_anchor": True,
        "reused_train_only_selector_stamp": REUSE_SELECTOR_STAMP,
        "minimum_free_mib_per_gpu": MIN_FREE_MIB,
        "check_interval_seconds": CHECK_INTERVAL_SECONDS,
        "anchor": str(anchor),
        "diagnostic_gate_passed": diagnostic.get("production_gate_passed"),
        "diagnostic_sequence_length": diagnostic.get("config", {}).get("seqlen"),
        "adapter_preflight_status": preflight.get("status"),
        "adapter_preflight_sequence_length": preflight.get("config", {}).get("seqlen"),
        "pipeline_log": str(log_path),
        "selected_gpus": [],
        "pipeline_outputs": [],
    })
    save(state, manifest, report)

    last_wait: dict[str, Any] | None = None
    while True:
        gpus, app_gpus = nvidia_snapshot()
        busy = {
            gpu for gpu, row in gpus.items()
            if int(row["free_mib"]) < MIN_FREE_MIB or gpu in app_gpus
        }
        eligible = [
            gpu for gpu, row in gpus.items()
            if int(row["free_mib"]) >= MIN_FREE_MIB and gpu not in app_gpus
        ]
        capacity = {
            "busy_gpus": sorted(busy),
            "free_mib": {str(gpu): int(gpus[gpu]["free_mib"]) for gpu in sorted(gpus)},
        }
        if len(eligible) >= PIPELINE_CARDS and len(busy) + PIPELINE_CARDS <= MAX_ACTIVE_CARDS:
            selected = sorted(eligible, key=lambda gpu: (-int(gpus[gpu]["free_mib"]), gpu))[:PIPELINE_CARDS]
            # Recheck after choosing GPUs to avoid a race with another job.
            fresh_gpus, fresh_apps = nvidia_snapshot()
            fresh_busy = {
                gpu for gpu, row in fresh_gpus.items()
                if int(row["free_mib"]) < MIN_FREE_MIB or gpu in fresh_apps
            }
            if any(gpu in fresh_busy for gpu in selected) or len(fresh_busy) + len(selected) > MAX_ACTIVE_CARDS:
                capacity = {
                    "busy_gpus": sorted(fresh_busy),
                    "free_mib": {str(gpu): int(fresh_gpus[gpu]["free_mib"]) for gpu in sorted(fresh_gpus)},
                }
                if capacity != last_wait:
                    state["capacity_snapshot"] = capacity
                    save(state, manifest, report)
                    last_wait = capacity
                time.sleep(CHECK_INTERVAL_SECONDS)
                continue
            gpus, busy = fresh_gpus, fresh_busy
            state["capacity_snapshot"] = {
                "busy_before_launch": sorted(busy),
                "free_mib": {str(gpu): int(gpus[gpu]["free_mib"]) for gpu in sorted(gpus)},
            }
            state["selected_gpus"] = selected
            state["status"] = "capacity_acquired"
            save(state, manifest, report)
            break
        if capacity != last_wait:
            state["capacity_snapshot"] = capacity
            save(state, manifest, report)
            last_wait = capacity
        time.sleep(CHECK_INTERVAL_SECONDS)

    gpu_list = ",".join(str(gpu) for gpu in selected)
    command = ["bash", str(PIPELINE), gpu_list, STAMP, str(anchor)]
    env = os.environ.copy()
    env.update({
        "PATH": f"/data01/home/zukang.xu/anaconda3/envs/xh2/bin:{env.get('PATH', '')}",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_ENABLE_PARALLEL_LOADING": "false",
        "HF_PARALLEL_LOADING_WORKERS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "PERBLOCK_OS_CPU_COUNT_CAP": "1",
        "PERBLOCK_REUSE_SELECTOR_STAMP": REUSE_SELECTOR_STAMP,
    })
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    state.update({
        "status": "running",
        "selected_gpus": selected,
        "pipeline_pid": process.pid,
        "command": command,
        "launched_at": now(),
        "capacity_snapshot": {
            "busy_before_launch": sorted(busy),
            "free_mib": {str(gpu): int(gpus[gpu]["free_mib"]) for gpu in sorted(gpus)},
        },
    })
    save(state, manifest, report)
    exit_code = process.wait()
    outputs = sorted(
        str(path) for path in RESULTS.glob(f"*{STAMP}*")
        if path.is_dir() and any((path / marker).is_file() for marker in ("COMPLETED.txt", "FAILED.txt"))
    )
    state["pipeline_exit_code"] = exit_code
    state["pipeline_outputs"] = outputs
    state["finished_at"] = now()
    state["status"] = "completed" if exit_code == 0 else "failed"
    save(state, manifest, report)
    return exit_code


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"dispatcher failed: {type(error).__name__}: {error}", file=sys.stderr)
        raise
