#!/usr/bin/env python3
"""Run one missing Table 1 evaluation chain on server 28."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
RUNTIME_CODE = RUNTIME / "code"
RESULTS = RUNTIME_CODE / "research_propagation/results/feishu_gaps_20261021"
REPORTS = PROJECT / "report"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
SIX_TASKS = PROJECT / "code/research_propagation/evaluate_six_tasks.py"
EIGHT_TASKS = PROJECT / "code/research_propagation/evaluate_llama8_tasks.py"
IFEVAL_RUNNER = PROJECT / "code/research_propagation/run_qwen_table1_ifeval_missing_20261025.sh"
TABLE3_RUNNER = PROJECT / "code/research_propagation/run_table3_deployment_pair_20261024.sh"
TASKS_6 = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")
TASKS_8 = (*TASKS_6[:5], "boolq", "mmlu", "winogrande")


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def base_env(gpus: list[int]) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_ENABLE_PARALLEL_LOADING": "false",
        "HF_PARALLEL_LOADING_WORKERS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "RAYON_NUM_THREADS": "1",
        "PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS": "1",
        "PERBLOCK_OS_CPU_COUNT_CAP": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONPATH": f"{RUNTIME / 'runtime_site'}:{RUNTIME_CODE}:{RUNTIME_CODE / 'research_propagation'}"
        + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
    })
    return env


def checkpoint_fingerprint(model_path: Path) -> str:
    known_metadata = {
        "config.json", "generation_config.json", "quantization_config.json",
        "model.safetensors.index.json", "pytorch_model.bin.index.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "vocab.json", "merges.txt",
    }
    suffixes = {".safetensors", ".bin", ".pt", ".pth", ".model", ".tiktoken"}
    files = [p for p in model_path.rglob("*") if p.is_file() and (p.name in known_metadata or p.suffix in suffixes)]
    if not any(p.suffix in suffixes for p in files):
        raise RuntimeError(f"no checkpoint weight files found: {model_path}")
    manifest = [{
        "path": p.relative_to(model_path).as_posix(),
        "size": p.stat().st_size,
        "mtime_ns": p.stat().st_mtime_ns,
    } for p in sorted(files)]
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def valid_ifeval_result(key: str, condition: str, model: Path, result_path: Path) -> bool:
    sample_path = result_path.with_name(f"{result_path.stem}_samples.jsonl")
    try:
        result = read_json(result_path)
        samples = sample_path.read_text(encoding="utf-8").splitlines()
        generation = result.get("generation") or {}
        thinking = True if key.startswith("qwen3_8_27b_") else False if key.startswith("qwen3_") else None
        return (
            result.get("complete") is True
            and result.get("task") == "ifeval"
            and result.get("model_key") == key
            and result.get("condition") == condition
            and result.get("model") == str(model.resolve())
            and result.get("lm_eval_version") == "0.4.4"
            and result.get("protocol_version") == "ifeval_explicit_chat_template_v2"
            and int(result.get("num_prompts", 0)) == 541
            and result.get("table_metric") == "prompt_level_strict_acc,none"
            and generation.get("enable_thinking") is thinking
            and generation.get("chat_template_control_applied") is (thinking is not None)
            and generation.get("think_trace_filter_applied") is (thinking is True)
            and result.get("checkpoint_fingerprint") == checkpoint_fingerprint(model)
            and len(samples) == 541
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False


def find_ifeval(key: str, condition: str, model: Path) -> Path | None:
    matches = []
    for result in RESULTS.glob(f"{key}_*/{key}.json"):
        if valid_ifeval_result(key, condition, model, result):
            matches.append(result)
    return max(matches, key=lambda p: p.stat().st_mtime) if matches else None


def complete_accuracy(path: Path, expected_tasks: tuple[str, ...]) -> bool:
    try:
        payload = read_json(path)
        return (
            payload.get("complete") is True
            and payload.get("lm_eval_version") == "0.4.4"
            and int(payload.get("completed_tasks", 0)) == len(expected_tasks)
            and set(payload.get("tasks", [])) == set(expected_tasks)
            and set(payload.get("task_metrics", {})) == set(expected_tasks)
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False


def completed_qwen27_spcr_output(anchor: Path) -> tuple[Path, Path] | None:
    """Reuse a finished, receipt-backed E13 output rather than quantizing it twice."""
    prefix = "qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_"
    candidates = sorted(
        (path for path in RESULTS.glob(f"{prefix}*") if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for output in candidates:
        completion = output / "COMPLETED.txt"
        summary_path = output / "quality/result_summary.json"
        final_model = output / "quality/quality/final/model"
        six_path = output / "quality/quality/final/six_tasks_full.json"
        spcr_freeze_path = output / "spcr/frozen/freeze_manifest.json"
        selector_freezes = sorted(
            RESULTS.glob("qwen3_8_27b_spcr_selector_*/freeze_manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        expected_source = PROJECT / "code/table_fill_runtime_20261021/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158"
        preflights = sorted(
            RESULTS.glob("qwen3_8_27b_spcr_adapter_preflight_midctx_*/preflight/preflight.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        passed_preflight = None
        for path in preflights:
            try:
                receipt = read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            config = receipt.get("config") or {}
            if (
                receipt.get("status") == "passed"
                and config.get("seqlen") == 256
                and config.get("text_source") == str(expected_source.resolve())
                and config.get("anchor") == str(anchor.resolve())
            ):
                passed_preflight = path.parent.parent
                break
        try:
            if not all(path.is_file() for path in (
                completion, summary_path, final_model / "config.json", spcr_freeze_path, six_path,
            )):
                continue
            if "status=complete" not in completion.read_text(encoding="utf-8").splitlines():
                continue
            summary = read_json(summary_path)
            spcr_freeze = read_json(spcr_freeze_path)
            six = read_json(six_path)
            selector_digest = spcr_freeze.get("train_selector_sha256")
            role_digest = spcr_freeze.get("data_role_manifest_sha256")
            selector_path = Path(spcr_freeze.get("train_selector", ""))
            role_path = Path(spcr_freeze.get("data_role_manifest", ""))
            if (
                not selector_digest
                or not role_digest
                or not selector_path.is_file()
                or not role_path.is_file()
                or hashlib.sha256(selector_path.read_bytes()).hexdigest() != selector_digest
                or hashlib.sha256(role_path.read_bytes()).hexdigest() != role_digest
            ):
                continue
            freeze = None
            for freeze_path in selector_freezes:
                try:
                    candidate_freeze = read_json(freeze_path)
                except (OSError, json.JSONDecodeError):
                    continue
                if (
                    candidate_freeze.get("selector_sha256") == selector_digest
                    and candidate_freeze.get("data_role_manifest_sha256") == role_digest
                ):
                    freeze = candidate_freeze
                    break
            if freeze is None:
                continue
            accepted_blocks = summary.get("accepted_blocks") or []
            ordered_queue = freeze.get("ordered_acquisition_queue") or []
            if (
                summary.get("status") != "complete"
                or not accepted_blocks
                or freeze.get("method") != "Qwen3.8-27B-RC2A-ACE-fused-SPCR-train-selector-v1"
                or freeze.get("source") != str(expected_source.resolve())
                or freeze.get("anchor") != str(anchor.resolve())
                or freeze.get("depth") != 64
                or freeze.get("fold_count") != 4
                or freeze.get("candidate_budget") != 4
                or freeze.get("seed") != 42
                or freeze.get("quality_metrics_read") is not False
                or freeze.get("heldout_or_test_read") is not False
                or not isinstance(ordered_queue, list)
                or len(ordered_queue) != 4
                or not {str(block) for block in accepted_blocks}.issubset({str(block) for block in ordered_queue})
                or not passed_preflight
                or not complete_accuracy(six_path, TASKS_6)
                or six.get("model_key") != "qwen3_8_27b_spcr_e13_b0p35_g0p55"
                or six.get("model") != str(final_model.resolve())
            ):
                continue
            return output, passed_preflight
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    return None


def find_resumable_llama70_source_accuracy(model: Path) -> Path | None:
    candidates: list[tuple[int, float, Path]] = []
    expected = {
        "model": str(model),
        "model_key": "llama31_70b_instruct_bf16_source",
        "tasks": list(TASKS_8),
        "num_fewshot": 0,
        "device_map": "auto",
        "max_memory_per_gpu": "48GiB",
        "dtype": "bfloat16",
        "batch_size": 1,
        "lm_eval_version": "0.4.4",
        "cuda_only_device_map": True,
    }
    for path in RESULTS.glob("llama31_70b_instruct_bf16_source_reference_*/eight_tasks_lm_eval_0_4_4.json"):
        try:
            payload = read_json(path)
            metrics = payload.get("task_metrics") or {}
            if any(payload.get(key) != value for key, value in expected.items()):
                continue
            if not metrics or set(metrics) - set(TASKS_8):
                continue
            if int(payload.get("completed_tasks", -1)) != len(metrics):
                continue
            candidates.append((len(metrics), path.stat().st_mtime, path))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
    if not candidates:
        return None
    return max(candidates)[2]


def write_accuracy_report(
    stamp: str, model_label: str, model_path: Path, payload: dict, tasks: tuple[str, ...],
    source_name: str, run_config: str,
) -> Path:
    labels = {
        "arc_challenge": "ARC-Challenge (acc_norm)",
        "arc_easy": "ARC-Easy (acc_norm)",
        "hellaswag": "HellaSwag (acc_norm)",
        "lambada_openai": "LAMBADA OpenAI (acc)",
        "piqa": "PIQA (acc)",
        "boolq": "BoolQ (acc)",
        "mmlu": "MMLU (acc)",
        "winogrande": "WinoGrande (acc)",
    }
    rows = []
    for task in tasks:
        metric = payload["task_metrics"][task]
        rows.append(f"| {labels[task]} | {100 * float(metric['primary_score']):.4f} | {int(metric.get('num_examples') or 0)} |")
    suite_name = "八任务" if len(tasks) == 8 else "六任务"
    report = REPORTS / f"{source_name}_{suite_name}_{stamp}_实验报告.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        f"# {model_label}{suite_name}准确率评测报告（{stamp}）", "",
        "## 实验目的", "",
        f"补齐飞书主表中 {model_label} 的{suite_name}准确率单元格，并将结果绑定到同一冻结 checkpoint。", "",
        "## 实验原理", "",
        f"使用固定版 lm-evaluation-harness 0.4.4 按 zero-shot 任务配置计算各任务主指标，并对 {len(tasks)} 项准确率等权宏平均。", "",
        "## 实验步骤", "",
        "1. 核验模型配置、权重分片、数据集缓存和 pinned lm-eval 版本。",
        "2. 以 BF16、贪心/任务默认生成配置运行尚未完成的任务。",
        "3. 校验任务清单、逐任务主指标、样本数及完整回执后汇总宏平均。", "",
        "## 实验配置", "",
        "| 项目 | 配置 |", "|---|---|",
        f"| 模型 | {model_label} |", f"| checkpoint | `{model_path}` |",
        f"| 测试集 | {', '.join(tasks)} |", "| 评测工具 | lm-evaluation-harness 0.4.4；仓库任务评测器 |",
        f"| 参数 | {run_config} |", f"| 结果文件 | `{payload.get('_result_path', '')}` |", "",
        "## 实验结果", "",
        "| 任务 | 主指标准确率 (%) | 有效样本数 |", "|---|---:|---:|", *rows,
        f"| **等权宏平均** | **{100 * float(payload['macro_average_accuracy']):.4f}** | — |", "",
        "## 结果边界", "",
        "该结果仅适用于上列 checkpoint、数据集与评测协议；没有进行 seed 重复或重新量化。", "",
    ]), encoding="utf-8")
    return report


def run_step(name: str, command: list[str], env: dict[str, str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] step={name}\n")
        stream.write("command=" + " ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_qwen27_spcr_pipeline(gpus: list[int], stamp: str, attempt: int, logs: Path) -> tuple[Path, str, Path]:
    if len(gpus) not in {2, 3, 4} or len(set(gpus)) != len(gpus):
        raise ValueError(f"Qwen3.8-27B SPCR requires two, three, or four distinct GPUs, got {gpus}")
    run_stamp = stamp if attempt == 0 else datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    anchor_root = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
    anchor = Path((anchor_root / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    existing = completed_qwen27_spcr_output(anchor)
    if existing is not None:
        output, preflight_output = existing
        prefix = "qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_"
        return output, output.name.removeprefix(prefix), preflight_output

    # The queue stamp includes a task key; the shell runner accepts timestamps only.
    if not re.fullmatch(r"\d{8}-\d{6}", run_stamp):
        run_stamp = run_stamp.split("_", 1)[0]
    if not re.fullmatch(r"\d{8}-\d{6}", run_stamp):
        run_stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
    preflight_script = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_adapter_preflight_20261024.sh"
    pipeline_script = PROJECT / "code/research_propagation/run_qwen3_8_27b_spcr_e13_pipeline_20261024.sh"
    preflight_output = RESULTS / f"qwen3_8_27b_spcr_adapter_preflight_{run_stamp}"
    spcr_output = RESULTS / f"qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_{run_stamp}"
    selector_output = RESULTS / f"qwen3_8_27b_spcr_selector_{run_stamp}"
    selector_config = PROJECT / f"code/research_propagation/configs/feishu_gaps_20261022/qwen3_8_27b_spcr_rc2a_ace_selector_{run_stamp}.json"
    role_manifest = PROJECT / f"code/research_propagation/configs/data_roles/qwen3_8_27b_spcr_roles_split42_seed42_source4x2048_{run_stamp}.json"
    if any(path.exists() for path in (preflight_output, spcr_output, selector_output, selector_config, role_manifest)):
        run_stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")
        preflight_output = RESULTS / f"qwen3_8_27b_spcr_adapter_preflight_{run_stamp}"
        spcr_output = RESULTS / f"qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_{run_stamp}"
    if not anchor.is_dir() or not (anchor / "config.json").is_file():
        raise FileNotFoundError(f"Qwen3.8-27B AutoRound anchor is unavailable: {anchor}")
    if not preflight_script.is_file() or not pipeline_script.is_file():
        raise FileNotFoundError("Qwen3.8-27B SPCR preflight or pipeline runner is missing")
    if attempt > 0:
        previous_preflight = RESULTS / f"qwen3_8_27b_spcr_adapter_preflight_{stamp}/preflight/preflight.json"
        if previous_preflight.is_file() and read_json(previous_preflight).get("status") == "failed":
            raise RuntimeError(
                "automatic retry stopped after the previous Qwen27 SPCR preflight failed; "
                "diagnose its export/reload mismatch before rerunning the same preflight"
            )

    run_step(
        "qwen27_adapter_preflight",
        ["bash", str(preflight_script), str(gpus[0]), run_stamp, str(anchor)],
        base_env([gpus[0]]), logs, PROJECT,
    )
    preflight_json = preflight_output / "preflight/preflight.json"
    if not (preflight_output / "COMPLETED.txt").is_file() or not preflight_json.is_file():
        raise RuntimeError(f"Qwen3.8-27B SPCR preflight has no complete receipt: {preflight_output}")
    preflight = read_json(preflight_json)
    if preflight.get("status") != "passed":
        raise RuntimeError(f"Qwen3.8-27B SPCR adapter preflight did not pass: {preflight.get('status')}")

    run_step(
        "qwen27_spcr_e13_pipeline",
        ["bash", str(pipeline_script), ",".join(map(str, gpus)), run_stamp, str(anchor)],
        base_env(gpus), logs, PROJECT,
    )
    summary_path = spcr_output / "quality/result_summary.json"
    final_model = spcr_output / "quality/quality/final/model"
    if not (spcr_output / "COMPLETED.txt").is_file() or not summary_path.is_file():
        raise RuntimeError(f"Qwen3.8-27B SPCR pipeline has no complete receipt: {spcr_output}")
    summary = read_json(summary_path)
    if summary.get("status") != "complete" or not summary.get("accepted_blocks"):
        raise RuntimeError(f"Qwen3.8-27B SPCR did not produce an accepted checkpoint: {summary.get('status')}")
    if not (final_model / "config.json").is_file():
        raise FileNotFoundError(f"Qwen3.8-27B SPCR final model is missing: {final_model}")
    return spcr_output, run_stamp, preflight_output


def task_spec(key: str) -> dict:
    qwen32_spcr = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final"
    qwen27_root = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458"
    qwen27_checkpoint = Path((qwen27_root / "checkpoint_path.txt").read_text(encoding="utf-8").strip())
    roots = {
        "qwen3_32b_anchor_combined": {
            "ifeval_key": "qwen3_32b_anchor_ifeval", "condition": "Qwen3-32B AutoRound完整量化锚点",
            "model": PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            "memory": "64GiB", "quality": "six_anchor",
        },
        "qwen3_32b_anchor_accuracy": {
            "ifeval_key": "", "condition": "Qwen3-32B AutoRound完整量化锚点",
            "model": PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            "memory": "64GiB", "quality": "six_anchor",
        },
        "qwen3_32b_anchor_ifeval": {
            "ifeval_key": "qwen3_32b_anchor_ifeval", "condition": "Qwen3-32B AutoRound完整量化锚点",
            "model": PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            "memory": "64GiB", "quality": None,
        },
        "qwen3_8_27b_anchor_accuracy": {
            "ifeval_key": "", "condition": "Qwen3.8-27B AutoRound完整量化锚点",
            "model": qwen27_checkpoint, "memory": "64GiB", "quality": "resume_qwen27_anchor",
        },
        "qwen3_8_27b_spcr_pipeline": {
            "ifeval_key": "", "condition": "Qwen3.8-27B 完整SPCR模型",
            "model": qwen27_checkpoint, "memory": "64GiB", "quality": None,
            "spcr_pipeline": True,
        },
        "qwen3_8_27b_anchor_ifeval": {
            "ifeval_key": "qwen3_8_27b_anchor_ifeval", "condition": "Qwen3.8-27B AutoRound完整量化锚点",
            "model": qwen27_checkpoint, "memory": "64GiB", "quality": None,
        },
        "qwen3_32b_spcr_combined": {
            "ifeval_key": "qwen3_32b_spcr_ifeval", "condition": "Qwen3-32B 完整SPCR模型",
            "model": qwen32_spcr / "model", "memory": "64GiB", "quality": "resume_qwen32_spcr",
        },
        "qwen3_32b_spcr_six_task_accuracy": {
            "ifeval_key": "", "condition": "Qwen3-32B 完整SPCR模型",
            "model": qwen32_spcr / "model", "memory": "64GiB", "quality": "resume_qwen32_spcr",
        },
        "qwen3_32b_spcr_ifeval": {
            "ifeval_key": "qwen3_32b_spcr_ifeval", "condition": "Qwen3-32B 完整SPCR模型",
            "model": qwen32_spcr / "model", "memory": "64GiB", "quality": None,
        },
        "qwen3_8_27b_anchor_combined": {
            "ifeval_key": "qwen3_8_27b_anchor_ifeval", "condition": "Qwen3.8-27B AutoRound完整量化锚点",
            "model": qwen27_checkpoint, "memory": "64GiB", "quality": "resume_qwen27_anchor",
        },
        "qwen3_14b_anchor_ifeval": {
            "ifeval_key": "qwen3_14b_anchor_ifeval", "condition": "Qwen3-14B AutoRound完整量化锚点",
            "model": PROJECT / "code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model",
            "memory": "64GiB", "quality": None,
        },
        "qwen3_14b_spcr_ifeval": {
            "ifeval_key": "qwen3_14b_spcr_ifeval", "condition": "Qwen3-14B 完整SPCR模型",
            "model": PROJECT / "code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model",
            "memory": "64GiB", "quality": None,
        },
        "qwen3_8b_spcr_ifeval": {
            "ifeval_key": "qwen3_8b_spcr_ifeval", "condition": "Qwen3-8B 完整SPCR模型",
            "model": RESULTS / "qwen3_8b_e13_candidate_budget16_20261021-2220/quality/quality/final/model",
            "memory": "64GiB", "quality": None,
        },
        "llama31_8b_spcr_e15_ifeval": {
            "ifeval_key": "llama31_8b_spcr_e15", "condition": "Llama3.1-8B-Instruct 完整SPCR模型",
            "model": PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model",
            "memory": "64GiB", "quality": None,
        },
        "llama31_70b_source_combined": {
            "ifeval_key": "llama31_70b_float_source_ifeval", "condition": "Llama3.1-70B-Instruct 浮点源",
            "model": Path("/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF"),
            "memory": "48GiB", "quality": "eight_source",
        },
        "qwen3_32b_deployment_pair": {
            "ifeval_key": "", "condition": "Qwen3-32B AutoRound/SPCR 成对部署",
            "model": PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model",
            "memory": "40GiB", "quality": None, "deployment": "qwen3_32b",
        },
        "llama2_7b_deployment_pair": {
            "ifeval_key": "", "condition": "Llama2-7B AutoRound/SPCR 成对部署",
            "model": RESULTS / "llama2_7b_autoround_w3a16g128_20261021-1850",
            "memory": "40GiB", "quality": None, "deployment": "llama2_7b",
        },
        "llama31_8b_deployment_pair": {
            "ifeval_key": "", "condition": "Llama3.1-8B-Instruct AutoRound/SPCR 成对部署",
            "model": PROJECT / "code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model",
            "memory": "40GiB", "quality": None, "deployment": "llama31_8b",
        },
    }
    if key not in roots:
        raise ValueError(f"unknown missing-table task: {key}")
    spec = roots[key]
    if not (spec["model"] / "config.json").is_file():
        raise FileNotFoundError(spec["model"] / "config.json")
    return spec


def run_deployment_pair(key: str, gpu: int, stamp: str, task_dir: Path, logs: Path) -> Path:
    """Run one frozen anchor/SPCR deployment pair using the validated table-3 builder."""
    from dispatch_gapfill_followups_gpu28_20261027 import make_pair_specs

    if key == "qwen3_32b":
        model = "Qwen3-32B"
        group = "table3_qwen3_32b"
        anchor = PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
        root = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418"
        spcr = root / "quality/quality/final/model"
        summary = root / "quality/result_summary.json"
        accepted = [13, 33, 34]
        bitwidth = read_json(spcr.parent / "effective_bitwidth.json")
        bitwidth_record = bitwidth.get("packed_checkpoint") or bitwidth.get("algorithmic") or {}
        expected_bits = float(bitwidth_record["effective_average_bits"])
    elif key == "llama2_7b":
        model = "Llama2-7B"
        group = "table3_llama2_7b"
        anchor = RESULTS / "llama2_7b_autoround_w3a16g128_20261021-1850"
        root = RESULTS / "llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930"
        spcr = root / "quality/quality/final/model"
        summary = root / "quality/result_summary.json"
        accepted = [0, 10, 14, 15]
        expected_bits = 3.6489
    elif key == "llama31_8b":
        model = "Llama3.1-8B-Instruct"
        group = "table3_llama31_8b"
        anchor = PROJECT / "code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
        root = PROJECT / "code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254"
        spcr = root / "quality/quality/final/model"
        summary = root / "quality/result_summary.json"
        accepted = [6]
        expected_bits = 4.8304
    else:
        raise ValueError(f"unknown deployment pair: {key}")

    specs = make_pair_specs(
        model, group, anchor, spcr, summary,
        expected_accepted=accepted, expected_bits=expected_bits,
    )
    label = f"{group}_{stamp}_gpu{gpu}"
    output = RESULTS / f"table3_{label}"
    output.mkdir(parents=True, exist_ok=False)
    spec_path = task_dir / "model_specs.json"
    spec_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    command = ["bash", str(TABLE3_RUNNER), str(gpu), label, str(spec_path), str(output)]
    run_step("deployment_pair", command, base_env([gpu]), logs, RUNTIME)
    if not (output / "COMPLETED.txt").is_file():
        raise RuntimeError(f"table-3 deployment pair has no completion receipt: {output}")
    return output


def run_accuracy(spec: dict, key: str, gpu: int, stamp: str, attempt: int, logs: Path) -> dict | None:
    quality = spec["quality"]
    if quality is None:
        return None
    if quality == "resume_qwen32_spcr":
        output = RESULTS / "qwen3_32b_spcr_e13_b035g060_20261024-032418/quality/quality/final/six_tasks_full_lm_eval_0_4_4.json"
        if not complete_accuracy(output, TASKS_6):
            command = [str(PYTHON), str(PROJECT / "code/research_propagation/resume_qwen3_32b_spcr_six_tasks_gpu28_20261027.py"), "--gpu", str(gpu), "--stamp", f"{stamp}_a{attempt}"]
            run_step("qwen32_spcr_six_tasks", command, base_env([gpu]), logs, RUNTIME)
        if not complete_accuracy(output, TASKS_6):
            raise RuntimeError(f"Qwen32 SPCR six-task result remains incomplete: {output}")
        payload = read_json(output)
        payload["_result_path"] = str(output)
        return payload
    if quality == "resume_qwen27_anchor":
        output = RESULTS / "qwen3_8_27b_autoround_unified_seed42_20261026-191458/six_tasks_full.json"
        if not complete_accuracy(output, TASKS_6):
            command = [str(PYTHON), str(PROJECT / "code/research_propagation/resume_qwen3_8_27b_autoround_six_tasks_gpu28_20261027.py"), "--gpu", str(gpu), "--stamp", f"{stamp}_a{attempt}"]
            run_step("qwen27_anchor_six_tasks", command, base_env([gpu]), logs, RUNTIME)
        if not complete_accuracy(output, TASKS_6):
            raise RuntimeError(f"Qwen27 AutoRound six-task result remains incomplete: {output}")
        payload = read_json(output)
        payload["_result_path"] = str(output)
        return payload
    if quality == "six_anchor":
        root = PROJECT / "code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801"
        output = root / f"six_tasks_table1_backfill_lm_eval_0_4_4_{stamp}_a{attempt}.json"
        samples = root / f"samples_table1_backfill_lm_eval_0_4_4_{stamp}_a{attempt}"
        if not complete_accuracy(output, TASKS_6):
            command = [
                str(PYTHON), str(SIX_TASKS), "--model", str(spec["model"]),
                "--model-key", "qwen3_32b_autoround_w3a16g128", "--output", str(output),
                "--samples-dir", str(samples), "--device", "cuda:0", "--device-map", "auto",
                "--max-memory-per-gpu", "64GiB", "--batch-size", "1", "--dtype", "bfloat16",
                "--trust-remote-code",
            ]
            run_step("qwen32_anchor_six_tasks", command, base_env([gpu]), logs, RUNTIME)
        payload = read_json(output)
        if not complete_accuracy(output, TASKS_6):
            raise RuntimeError(f"Qwen32 anchor six-task result remains incomplete: {output}")
        payload["_result_path"] = str(output)
        report = write_accuracy_report(
            stamp, "Qwen3-32B AutoRound锚点", spec["model"], payload, TASKS_6,
            "qwen3_32b_autoround_anchor", "BF16；zero-shot；batch size 1；device_map=auto；max_memory_per_gpu=64GiB",
        )
        return {**payload, "report": str(report)}
    if quality == "eight_source":
        output = find_resumable_llama70_source_accuracy(spec["model"])
        if output is None:
            output = RESULTS / f"llama31_70b_instruct_bf16_source_reference_{stamp}/eight_tasks_lm_eval_0_4_4.json"
        if not complete_accuracy(output, TASKS_8):
            command = [
                str(PYTHON), str(EIGHT_TASKS), "--model", str(spec["model"]),
                "--model-key", "llama31_70b_instruct_bf16_source", "--output", str(output),
                "--device", "cuda:0", "--device-map", "auto", "--max-memory-per-gpu", "48GiB",
                "--batch-size", "1", "--dtype", "bfloat16", "--trust-remote-code",
                "--require-cuda-only-device-map",
            ]
            run_step("llama70_source_eight_tasks", command, base_env([0, 1, 2]), logs, RUNTIME)
        payload = read_json(output)
        if not complete_accuracy(output, TASKS_8) or payload.get("cuda_only_device_map") is not True:
            raise RuntimeError(f"Llama70 source eight-task result is incomplete or offloaded: {output}")
        payload["_result_path"] = str(output)
        report = write_accuracy_report(
            stamp, "Llama3.1-70B-Instruct 浮点源", spec["model"], payload, TASKS_8,
            "llama31_70b_bf16_source", "BF16；zero-shot；batch size 1；device_map=auto；3张GPU；max_memory_per_gpu=48GiB；无CPU/disk offload",
        )
        return {**payload, "report": str(report)}
    raise RuntimeError(f"unsupported quality stage {quality}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-key", required=True)
    parser.add_argument("--gpu-list", required=True)
    parser.add_argument("--queue-dir", required=True, type=Path)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    gpus = [int(value) for value in args.gpu_list.split(",") if value.strip()]
    spec = task_spec(args.task_key)
    if not gpus or any(gpu not in range(8) for gpu in gpus):
        raise ValueError(f"invalid physical GPU list: {gpus}")
    if not PYTHON.is_file() or not IFEVAL_RUNNER.is_file():
        raise FileNotFoundError("server-28 runtime, Python, or IFEval runner is missing")

    task_dir = args.queue_dir / args.task_key / f"attempt_{args.attempt}"
    task_dir.mkdir(parents=True, exist_ok=True)
    status_path = task_dir / "task_status.json"
    log_path = task_dir / "chain.log"
    status = {
        "task_key": args.task_key, "attempt": args.attempt, "gpus": gpus,
        "status": "running", "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "model": str(spec["model"]), "ifeval_key": spec["ifeval_key"],
        "condition": spec["condition"],
    }
    atomic_json(status_path, status)
    try:
        if spec.get("spcr_pipeline"):
            output, pipeline_stamp, preflight_output = run_qwen27_spcr_pipeline(
                gpus, args.stamp, args.attempt, log_path,
            )
            summary = read_json(output / "quality/result_summary.json")
            status.update({
                "spcr_output": str(output),
                "pipeline_stamp": pipeline_stamp,
                "preflight_output": str(preflight_output),
                "quality_summary": str(output / "quality/result_summary.json"),
                "accepted_blocks": summary.get("accepted_blocks", []),
                "status": "complete",
                "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            })
            atomic_json(status_path, status)
            return
        if spec.get("deployment"):
            output = run_deployment_pair(spec["deployment"], gpus[0], args.stamp, task_dir, log_path)
            status.update({
                "deployment_output": str(output),
                "status": "complete",
                "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            })
            atomic_json(status_path, status)
            return

        accuracy = run_accuracy(spec, args.task_key, gpus[0], args.stamp, args.attempt, log_path)
        if accuracy is not None:
            status["accuracy_result"] = accuracy.get("_result_path") or accuracy.get("report")
            status["accuracy_complete"] = True

        if spec["ifeval_key"]:
            existing = find_ifeval(spec["ifeval_key"], spec["condition"], spec["model"])
            if existing is not None:
                status["ifeval_result"] = str(existing)
                status["ifeval_reused"] = True
            else:
                gpu_tag = "-".join(map(str, gpus))
                suffix = f"_retry{args.attempt}" if args.attempt else ""
                output_dir = RESULTS / f"{spec['ifeval_key']}_gpu{gpu_tag}_backfill_{args.stamp}{suffix}"
                command = [
                    "bash", str(IFEVAL_RUNNER), args.gpu_list, spec["ifeval_key"],
                    spec["condition"], str(spec["model"]), str(output_dir), spec["memory"],
                ]
                run_step("ifeval", command, base_env(gpus), log_path, PROJECT)
                result_path = output_dir / f"{spec['ifeval_key']}.json"
                if not valid_ifeval_result(spec["ifeval_key"], spec["condition"], spec["model"], result_path):
                    raise RuntimeError(f"IFEval receipt is missing or invalid: {result_path}")
                status["ifeval_result"] = str(result_path)
                status["ifeval_reused"] = False
        else:
            status["ifeval_not_requested"] = True

        status.update({
            "status": "complete",
            "completed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        })
        atomic_json(status_path, status)
    except Exception as exc:
        status.update({
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "failed_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "traceback": traceback.format_exc(),
        })
        atomic_json(status_path, status)
        raise


if __name__ == "__main__":
    main()
