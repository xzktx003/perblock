#!/usr/bin/env python3
"""Complete Qwen3-32B SPCR quality metrics under the pinned lm-eval 0.4.4 protocol."""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


PROJECT = Path(__file__).resolve().parents[2]
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
CODE = RUNTIME / "code"
RESULTS = CODE / "research_propagation/results/feishu_gaps_20261021"
LABEL = "qwen3_32b_spcr_e13_b035g060_20261024-032418"
OUT = RESULTS / LABEL
QUEUE = RESULTS / "logs/qwen3_32b_spcr_quality_resume_recovery_20261026"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
SOURCE = Path("/data01/home/zukang.xu/.cache/models/Qwen3-32B")
FINAL = OUT / "quality/quality/final"
SIX = FINAL / "six_tasks_full_lm_eval_0_4_4.json"
SAMPLES = FINAL / "samples_lm_eval_0_4_4"
CANONICAL_SIX = FINAL / "six_tasks_full.json"
BITWIDTH = FINAL / "effective_bitwidth.json"
QUALITY_SUMMARY = OUT / "quality/result_summary.json"
# Reserve GPU 4 and 7 for one-card follow-up evaluations while this four-card
# Qwen3-32B quality recovery runs on 0..3.
ALLOWED_GPU_IDS = {0, 1, 2, 3}
MAX_ACTIVE_ROOTS = 6
MIN_GPUS_PER_32B_TASK = 4
REQUIRED_TASKS = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")


def log(message: str) -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "recovery.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
        if len(argv) >= 2 and argv[0] == "bash" and "/code/research_propagation/run_" in argv[1] and argv[1].endswith(".sh"):
            count += 1
    return count


def active_gpu_programs() -> int:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    return len({line.strip() for line in output.splitlines() if line.strip().isdigit()})


def active_task_count() -> int:
    return max(active_roots(), active_gpu_programs())


def free_gpus() -> list[int]:
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()
    occupied = {row.strip() for row in apps if row.strip()}
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for row in rows.splitlines():
        index, uuid, used = (part.strip() for part in row.split(","))
        gpu = int(index)
        if gpu in ALLOWED_GPU_IDS and int(used) <= 2048 and uuid not in occupied:
            free.append(gpu)
    return free


def receipt(status: str, **fields: object) -> None:
    lines = [f"status={status}"]
    lines.extend(f"{key}={value}" for key, value in fields.items())
    (OUT / "COMPLETED.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (QUEUE / "COMPLETED.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finish_evaluation() -> None:
    six = read_json(SIX)
    if six.get("complete") is not True or int(six.get("completed_tasks", 0)) != 6:
        raise RuntimeError("six-task lm-eval output is still incomplete")
    if six.get("lm_eval_version") != "0.4.4" or set(six.get("tasks", [])) != set(REQUIRED_TASKS):
        raise RuntimeError("six-task output does not match the pinned evaluation protocol")

    if not BITWIDTH.is_file():
        subprocess.run(
            [
                str(PYTHON), "-u", str(CODE / "public_baselines/audit_effective_bitwidth.py"),
                "--reference-model", str(SOURCE), "--packed-model", str(FINAL / "model"),
                "--method", "Qwen3-32B-SPCR-E13-beta0.35-gamma0.60-W3A16-G128",
                "--bits", "3", "--group-size", "128", "--scale-bits", "16",
                "--zero-bits", "3", "--residual-bits", "16", "--output", str(BITWIDTH),
            ],
            cwd=RUNTIME,
            check=True,
        )

    lane_summary = read_json(OUT / f"run/exact/{LABEL}/result_summary.json")
    freeze = read_json(OUT / "run/frozen/freeze_manifest.json")
    selection = read_json(OUT / f"quality/quality/cirs_selection/{LABEL}_selection.json")
    composition = read_json(FINAL / "composition_manifest.json")
    wiki = read_json(FINAL / "wikitext2_ppl_full.json")
    c4 = read_json(FINAL / "c4_ppl_128x2048.json")
    bits = read_json(BITWIDTH)
    final_index = read_json(FINAL / "model/model.safetensors.index.json")

    if "budget_matched_control_sets" in freeze and LABEL in freeze["budget_matched_control_sets"]:
        frozen = sorted(int(block) for block in freeze["budget_matched_control_sets"][LABEL])
    elif "control_sets" in freeze and LABEL in freeze["control_sets"]:
        frozen = sorted(int(block) for block in freeze["control_sets"][LABEL])
    else:
        frozen = sorted(int(block) for block in freeze.get("frozen_candidate_blocks", []))
    selected = sorted(int(block) for block in lane_summary["exact_selected_blocks"])
    materialized = sorted(int(block) for block in lane_summary["materialized_blocks"])
    accepted = sorted(int(block) for block in selection.get("accepted_blocks", []))
    if not selected or selected != materialized or not set(selected).issubset(frozen) or not accepted:
        raise RuntimeError("candidate/freeze/CIRS block audit is inconsistent")

    weight_map = final_index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError("composed model index is missing or invalid")
    accepted_key_count = sum(
        1 for key in weight_map if any(f"layers.{block}." in key for block in accepted)
    )
    replaced_tensors = int(composition.get("replaced_tensors", 0))
    replaced_bytes = int(composition.get("replaced_payload_bytes", 0))
    if accepted_key_count < replaced_tensors or replaced_tensors <= 0 or replaced_bytes <= 0:
        raise RuntimeError("composed model tensor audit is incomplete")

    wiki_ppl = float(wiki["perplexity"])
    c4_ppl = float(c4["perplexity"])
    macro = float(six["macro_average_accuracy"])
    bit_record = bits.get("packed_checkpoint") or bits.get("algorithmic")
    if not isinstance(bit_record, dict) or not math.isfinite(float(bit_record["effective_average_bits"])):
        raise RuntimeError("effective bit-width audit is missing")
    if not all(math.isfinite(value) and value > 0 for value in (wiki_ppl, c4_ppl)):
        raise RuntimeError("PPL artifact contains an invalid metric")

    result = {
        "method": "RAUBA-budget-control-quality",
        "pipeline_method": "RAUBA-budget-control-quality",
        "selector_method": lane_summary.get("selector_method", lane_summary.get("method")),
        "lane": LABEL,
        "status": "complete",
        "accepted_blocks": accepted,
        "cirs_formal_accepted_blocks": accepted,
        "source_run_dir": str((OUT / "run").resolve()),
        "source_exact_probe": str((OUT / f"run/exact/{LABEL}/probe.json").resolve()),
        "source_freeze_manifest": str((OUT / "run/frozen/freeze_manifest.json").resolve()),
        "frozen_candidate_blocks": frozen,
        "exact_selected_blocks": selected,
        "materialized_blocks": materialized,
        "quality_metrics_run": True,
        "historical_quality_reuse": False,
        "quality_metrics_used_for_selection": False,
        "wikitext2_ppl": wiki_ppl,
        "c4_ppl_128x2048": c4_ppl,
        "six_task_macro": macro,
        "lm_eval_version": six["lm_eval_version"],
        "effective_average_bits": float(bit_record["effective_average_bits"]),
        "effective_bitwidth_basis": "measured_packed_payload",
        "anchor_representation": "packed",
        "composition_audit": {
            "replaced_tensors": replaced_tensors,
            "replaced_payload_bytes": replaced_bytes,
            "accepted_block_index_entries": accepted_key_count,
            "indexed_patch_tensors": None,
            "patch_shard": composition.get("patch_shard"),
        },
        "composition_mode": selection.get("composition_mode", "sequential"),
        "final_gate_applied": selection.get("final_gate_applied", True),
        "final_dir": str(FINAL.resolve()),
        "recovered_from_partial_six_task_run": True,
        "recorded_at_unix": time.time(),
    }
    if CANONICAL_SIX.is_file():
        prior = read_json(CANONICAL_SIX)
        if prior.get("lm_eval_version") != "0.4.4":
            archive = FINAL / "six_tasks_full_pre_lm_eval_0_4_4.json"
            if not archive.exists():
                shutil.copy2(CANONICAL_SIX, archive)
    CANONICAL_SIX.write_text(json.dumps(six, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    QUALITY_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_SUMMARY.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = PROJECT / "report" / f"{LABEL}_quality_recovery_{time.strftime('%Y%m%d-%H%M%S')}_实验报告.md"
    task_rows = [
        f"| {task} | {six['task_metrics'][task]['primary_score'] * 100:.4f}% |"
        for task in REQUIRED_TASKS
    ]
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        "\n".join([
            "# Qwen3-32B SPCR 完整质量评测恢复报告", "",
            "## 实验目的", "",
            "对已冻结的 Qwen3-32B SPCR 候选模型按固定 lm-eval 0.4.4 协议完成六项准确率评测，并汇总 WikiText-2、C4 PPL 与有效位宽结果。",
            "",
            "## 实验原理", "",
            "质量评测使用冻结的 4-block 候选队列，经 CIRS 门控后生成最终模型。测试指标只用于报告，不参与候选选择。旧版五项准确率产物缺少 lm-eval 版本记录，因此保留作审计并在本轮按固定 0.4.4 协议从头评测六项任务。",
            "",
            "## 实验步骤", "",
            "1. 校验冻结候选、CIRS 接受块、合成模型索引和已保存 PPL 结果。",
            "2. 使用仓库固定的 lm-eval 0.4.4 评测六项任务，并保存逐样本输出。",
            "3. 审计合成 checkpoint 的有效平均位宽，归档旧版部分结果，生成完整质量摘要和本报告。",
            "",
            "## 实验配置", "",
            "| 项目 | 配置 |", "|---|---|",
            "| 模型 | Qwen3-32B |",
            "| 方法 | AutoRound W3A16/G128 锚点上的 fused SPCR-E13 |",
            "| 融合参数 | β=0.35，γ=0.60，ν=1，top-k=64，固定候选预算4 |",
            "| 量化参数 | W3A16/G128；校准序列长度2048；seed=42 |",
            "| 准确率测试集 | ARC-Challenge、ARC-Easy、HellaSwag、LAMBADA、PIQA、WinoGrande |",
            "| PPL 测试集 | WikiText-2 test；C4 validation 128×2048 |",
            "| 工具 | 仓库 `evaluate_six_tasks.py`、`evaluate_ppl.py`、`audit_effective_bitwidth.py`；lm-eval 0.4.4 |",
            "| 运行设备 | 物理 GPU `" + str(six.get("physical_gpu", "unknown")) + "`；每卡显存上限24GiB |",
            "",
            "## 实验结果", "",
            "| 指标 | 结果 |", "|---|---:|",
            *task_rows,
            f"| 六任务宏平均 | {macro * 100:.4f}% |",
            f"| WikiText-2 PPL ↓ | {wiki_ppl:.6f} |",
            f"| C4 PPL（128×2048）↓ | {c4_ppl:.6f} |",
            f"| 有效平均位宽 | {float(bit_record['effective_average_bits']):.6f} bits/weight |",
            f"| CIRS 接受候选块 | {accepted} |",
            "",
            "## 结果文件", "",
            f"- 结果目录：`{OUT}`",
            f"- 质量摘要：`{QUALITY_SUMMARY}`",
            f"- 六任务结果：`{CANONICAL_SIX}`（lm-eval 0.4.4）",
            f"- 最终模型：`{FINAL / 'model'}`",
        ]) + "\n",
        encoding="utf-8",
    )
    receipt("complete", quality_summary=QUALITY_SUMMARY, report=report, recovered_partial_run=True)
    log(f"recovery complete; report={report}")


def main() -> None:
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "recovery.lock").open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        (QUEUE / "watcher.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        if QUALITY_SUMMARY.is_file() and read_json(QUALITY_SUMMARY).get("status") == "complete":
            receipt("complete", quality_summary=QUALITY_SUMMARY, already_complete=True)
            return
        if not (FINAL / "model/config.json").is_file() or not CANONICAL_SIX.is_file():
            raise FileNotFoundError("the composed model or earlier partial six-task result is missing")
        expected = {
            "model": str((FINAL / "model").resolve()),
            "model_key": "qwen3_32b_spcr_e13_b0p35_g0p60",
            "tasks": list(REQUIRED_TASKS),
            "lm_eval_version": "0.4.4",
            "device_map": "auto",
            "max_memory_per_gpu": "24GiB",
            "dtype": "bfloat16",
            "batch_size": 1,
            "samples_dir": str(SAMPLES.resolve()),
        }
        payload = read_json(SIX) if SIX.is_file() else {}
        if SIX.is_file():
            for key, value in expected.items():
                if payload.get(key) != value:
                    raise RuntimeError(f"partial lm-eval 0.4.4 artifact has unexpected {key}: {payload.get(key)!r}")
        if payload.get("complete") is not True or int(payload.get("completed_tasks", 0)) != 6:
            attempts = 0
            while attempts < 3:
                gpus = []
                while len(gpus) < MIN_GPUS_PER_32B_TASK or active_task_count() >= MAX_ACTIVE_ROOTS:
                    gpus = free_gpus()[:MIN_GPUS_PER_32B_TASK]
                    if len(gpus) < MIN_GPUS_PER_32B_TASK or active_task_count() >= MAX_ACTIVE_ROOTS:
                        time.sleep(30)
                attempts += 1
                gpu_list = ",".join(map(str, gpus))
                log(f"running pinned lm-eval 0.4.4 on GPUs {gpu_list}; active_tasks_before_launch={active_task_count()}")
                env = os.environ.copy()
                env.update({
                    "CUDA_VISIBLE_DEVICES": gpu_list,
                    "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_ENABLE_PARALLEL_LOADING": "false", "HF_PARALLEL_LOADING_WORKERS": "1",
                    "TOKENIZERS_PARALLELISM": "false", "PERBLOCK_OS_CPU_COUNT_CAP": "1",
                    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "PYTHONPATH": f"{RUNTIME / 'runtime_site'}:{CODE}:{CODE / 'research_propagation'}"
                    + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
                })
                command = [
                    str(PYTHON), "-u", str(CODE / "research_propagation/evaluate_six_tasks.py"),
                    "--model", str(FINAL / "model"), "--model-key", expected["model_key"],
                    "--output", str(SIX), "--samples-dir", str(SAMPLES),
                    "--device", "cuda:0", "--device-map", "auto", "--max-memory-per-gpu", "24GiB",
                    "--batch-size", "1", "--dtype", "bfloat16", "--trust-remote-code",
                ]
                with (QUEUE / "six_task_resume.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"\n[attempt {attempts}] GPUs={gpu_list} command={' '.join(command)}\n")
                    stream.flush()
                    completed = subprocess.run(command, cwd=RUNTIME, env=env, stdout=stream, stderr=subprocess.STDOUT)
                payload = read_json(SIX) if SIX.is_file() else {}
                if payload.get("complete") is True and int(payload.get("completed_tasks", 0)) == 6:
                    break
                log(f"resume attempt {attempts} returned {completed.returncode}; completed_tasks={payload.get('completed_tasks')}")
            if payload.get("complete") is not True or int(payload.get("completed_tasks", 0)) != 6:
                raise RuntimeError("six-task evaluation remained incomplete after three resumable attempts")

        finish_evaluation()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        QUEUE.mkdir(parents=True, exist_ok=True)
        OUT.mkdir(parents=True, exist_ok=True)
        message = f"{type(exc).__name__}: {exc}"
        (QUEUE / "FAILED.txt").write_text(
            f"status=failed\nerror={message}\nfailed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        (OUT / "FAILED.txt").write_text(
            f"status=failed\nerror={message}\nfailed_at={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n",
            encoding="utf-8",
        )
        log(f"recovery failed: {message}")
        raise
