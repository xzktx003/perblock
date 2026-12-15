#!/usr/bin/env python3
"""Run the missing Qwen3.8-27B HellaSwag evaluation as disjoint lm-eval shards."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
CODE = RUNTIME / "code"
RESULTS = CODE / "research_propagation/results/feishu_gaps_20261021"
REPORTS = PROJECT / "report"
PYTHON = Path("/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python")
MODEL_KEY = "qwen3_8_27b_spcr_e13_b0p35_g0p55"
TASK = "hellaswag"
TASKS = ("arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande")
EXPECTED_METRIC = "acc_norm,none"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def configure_env(gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_ENABLE_PARALLEL_LOADING": "false",
        "HF_PARALLEL_LOADING_WORKERS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "RAYON_NUM_THREADS": "1",
        "PERBLOCK_OS_CPU_COUNT_CAP": "1",
        "PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    paths = [str(RUNTIME / "runtime_site"), str(CODE), str(CODE / "research_propagation")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(paths)
    return env


def run_worker(args: argparse.Namespace) -> int:
    # Import the same pinned loader and compatibility patches as the canonical evaluator.
    sys.path.insert(0, str(CODE / "research_propagation"))
    from evaluate_six_tasks import (
        _activate_pinned_lm_eval,
        _limit_lm_eval_bootstrap_workers,
        _patch_hflm_model_call,
        _patch_legacy_dataset_repo_aliases,
        _load_model,
    )

    started = time.monotonic()
    version = _activate_pinned_lm_eval()
    if version != "0.4.4":
        raise RuntimeError(f"expected pinned lm-eval 0.4.4, loaded {version}")
    _patch_legacy_dataset_repo_aliases()
    _patch_hflm_model_call()
    _limit_lm_eval_bootstrap_workers()

    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager, get_task_dict

    task_manager = TaskManager(verbosity="INFO")
    task = get_task_dict([TASK], task_manager)[TASK]
    all_docs = task.eval_docs
    total_docs = len(all_docs)
    if not 0 <= args.doc_start < args.doc_stop <= total_docs:
        raise ValueError(
            f"invalid HellaSwag shard range [{args.doc_start},{args.doc_stop}) for {total_docs} docs"
        )

    def shard_docs():
        indices = range(args.doc_start, args.doc_stop)
        if hasattr(all_docs, "select"):
            return all_docs.select(indices)
        return list(all_docs)[args.doc_start:args.doc_stop]

    # Task.eval_docs resolves to validation_docs for HellaSwag; the shard changes
    # only the disjoint document slice, preserving its prompt/choice/metric code.
    task.validation_docs = shard_docs
    model_args = argparse.Namespace(
        model=str(args.checkpoint),
        model_key=MODEL_KEY,
        output=str(args.output_json),
        samples_dir=args.samples_dir,
        device="cuda:0",
        device_map="auto",
        max_memory_per_gpu=args.max_memory_per_gpu,
        dtype="bfloat16",
        loader="transformers",
        gptq_backend="torch",
        trust_remote_code=True,
        batch_size=1,
    )
    tokenizer, model, loader_wrapper = _load_model(model_args)
    hflm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        device="cuda:0",
        dtype=__import__("torch").bfloat16,
        batch_size=1,
        max_batch_size=1,
    )
    _ = loader_wrapper

    result = simple_evaluate(
        model=hflm,
        model_args=None,
        tasks=[task],
        num_fewshot=0,
        batch_size=1,
        max_batch_size=1,
        task_manager=task_manager,
        log_samples=True,
    )
    metrics = result["results"][TASK]
    n_samples = result.get("n-samples", {}).get(TASK)
    if isinstance(n_samples, dict):
        n_samples = n_samples.get("effective", n_samples.get("original"))
    samples = result.get("samples", {}).get(TASK) or []
    if int(n_samples or 0) != args.doc_stop - args.doc_start or len(samples) != args.doc_stop - args.doc_start:
        raise RuntimeError(
            f"shard sample count mismatch: n-samples={n_samples}, logged={len(samples)}, "
            f"range=[{args.doc_start},{args.doc_stop})"
        )
    if EXPECTED_METRIC not in metrics:
        raise RuntimeError(f"missing HellaSwag primary metric {EXPECTED_METRIC}: {sorted(metrics)}")

    args.samples_dir.mkdir(parents=True, exist_ok=True)
    samples_path = args.samples_dir / "hellaswag.jsonl"
    with samples_path.open("w", encoding="utf-8") as stream:
        for sample in samples:
            stream.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")
    payload = {
        "status": "complete",
        "task": TASK,
        "model_key": MODEL_KEY,
        "model": str(args.checkpoint),
        "lm_eval_version": version,
        "metric": EXPECTED_METRIC,
        "primary_score": float(metrics[EXPECTED_METRIC]),
        "raw_metrics": {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        },
        "num_examples": int(n_samples),
        "dataset_total_docs": total_docs,
        "doc_start": args.doc_start,
        "doc_stop": args.doc_stop,
        "physical_gpu": args.gpu,
        "batch_size": 1,
        "dtype": "bfloat16",
        "device_map": "auto",
        "max_memory_per_gpu": args.max_memory_per_gpu,
        "samples_file": str(samples_path),
        "elapsed_seconds": time.monotonic() - started,
        "completed_at": now(),
    }
    write_json(args.output_json, payload)
    return 0


def validate_partial(partial_json: Path, checkpoint: Path, quality_summary: Path) -> dict[str, Any]:
    payload = read_json(partial_json)
    if (
        payload.get("model") != str(checkpoint)
        or payload.get("model_key") != MODEL_KEY
        or payload.get("tasks") != list(TASKS)
        or payload.get("lm_eval_version") != "0.4.4"
        or payload.get("batch_size") != 1
        or payload.get("complete") is not False
        or set(payload.get("task_metrics", {})) != set(TASKS) - {TASK}
    ):
        raise RuntimeError("resume JSON must contain the five complete batch-size-1 task receipts only")
    samples_dir = Path(payload["samples_dir"])
    for task in set(TASKS) - {TASK}:
        samples = samples_dir / f"{task}.jsonl"
        expected = int(payload["task_metrics"][task].get("num_examples") or 0)
        if not samples.is_file() or len(samples.read_text(encoding="utf-8").splitlines()) != expected:
            raise RuntimeError(f"existing completed task samples are incomplete: {task}")

    quality = read_json(quality_summary)
    if not (
        quality.get("status") == "certificate_ready"
        and quality.get("accepted_set_frozen") is True
        and quality.get("selection_frozen_before_quality") is True
        and quality.get("quality_metrics_read") is False
        and quality.get("heldout_or_test_read") is False
        and quality.get("accepted_blocks")
    ):
        raise RuntimeError("SPCR quality certificate is not frozen before held-out evaluation")
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(checkpoint / "config.json")
    if not any(
        path.is_file()
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for path in checkpoint.glob(pattern)
    ):
        raise FileNotFoundError(f"model weights not found in {checkpoint}")
    return payload


def merge_shards(
    partial_json: Path,
    output_root: Path,
    shard_count: int,
    samples_dir: Path,
    expected_total: int,
) -> dict[str, Any]:
    receipts = [read_json(output_root / f"shard_{index}" / "result.json") for index in range(shard_count)]
    receipts.sort(key=lambda item: item["doc_start"])
    expected_start = 0
    total_count = 0
    weighted_score = 0.0
    raw_names = set.intersection(*(set(item["raw_metrics"]) for item in receipts))
    raw_weighted = {name: 0.0 for name in raw_names}
    merged_samples: list[dict[str, Any]] = []
    for receipt in receipts:
        start, stop = int(receipt["doc_start"]), int(receipt["doc_stop"])
        count = int(receipt["num_examples"])
        if (
            receipt.get("status") != "complete"
            or receipt.get("task") != TASK
            or receipt.get("model_key") != MODEL_KEY
            or receipt.get("lm_eval_version") != "0.4.4"
            or receipt.get("metric") != EXPECTED_METRIC
            or receipt.get("batch_size") != 1
            or receipt.get("dataset_total_docs") != expected_total
            or start != expected_start
            or stop - start != count
        ):
            raise RuntimeError(f"invalid or overlapping HellaSwag shard receipt: {receipt}")
        expected_start = stop
        total_count += count
        weighted_score += float(receipt["primary_score"]) * count
        for name in raw_names:
            raw_weighted[name] += float(receipt["raw_metrics"][name]) * count
        sample_file = Path(receipt["samples_file"])
        sample_rows = [json.loads(line) for line in sample_file.read_text(encoding="utf-8").splitlines()]
        if len(sample_rows) != count:
            raise RuntimeError(f"sample receipt row count mismatch: {sample_file}")
        for row in sample_rows:
            doc_id = row.get("doc_id")
            if not isinstance(doc_id, int) or not 0 <= doc_id < count:
                raise RuntimeError(f"invalid shard-local doc_id in {sample_file}: {doc_id!r}")
            row["doc_id"] = start + doc_id
            merged_samples.append(row)

    if total_count != expected_total or expected_start != expected_total:
        raise RuntimeError(f"HellaSwag shard coverage is {total_count}/{expected_total}")
    merged_samples.sort(key=lambda item: item["doc_id"])
    if [row["doc_id"] for row in merged_samples] != list(range(expected_total)):
        raise RuntimeError("merged HellaSwag sample IDs are not a complete disjoint cover")
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_path = samples_dir / "hellaswag.jsonl"
    temporary_samples = sample_path.with_suffix(".jsonl.tmp")
    with temporary_samples.open("w", encoding="utf-8") as stream:
        for row in merged_samples:
            stream.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    temporary_samples.replace(sample_path)

    payload = read_json(partial_json)
    if set(payload.get("task_metrics", {})) != set(TASKS) - {TASK}:
        raise RuntimeError("the canonical result changed while HellaSwag shards were running")
    payload["task_metrics"][TASK] = {
        "primary_metric": EXPECTED_METRIC,
        "primary_score": weighted_score / total_count,
        "num_examples": total_count,
        "elapsed_seconds": max(float(item["elapsed_seconds"]) for item in receipts),
        "raw": {key: value / total_count for key, value in raw_weighted.items()},
    }
    scores = [float(payload["task_metrics"][task]["primary_score"]) for task in TASKS]
    payload["macro_average_accuracy"] = sum(scores) / len(scores)
    payload["completed_tasks"] = len(TASKS)
    payload["complete"] = True
    payload.setdefault("task_provenance", {})[TASK] = {
        "parallel_shards": shard_count,
        "physical_gpus": [item["physical_gpu"] for item in receipts],
        "batch_size": 1,
        "dtype": "bfloat16",
        "lm_eval_version": "0.4.4",
        "primary_metric": EXPECTED_METRIC,
        "document_ranges": [[item["doc_start"], item["doc_stop"]] for item in receipts],
    }
    write_json(partial_json, payload)
    return payload


def run_parent(args: argparse.Namespace) -> int:
    checkpoint = args.checkpoint.resolve()
    quality_summary = args.quality_summary.resolve()
    partial_json = args.resume_json.resolve()
    partial = validate_partial(partial_json, checkpoint, quality_summary)
    output_root = RESULTS / f"qwen3_8_27b_spcr_hellaswag_shards_gpu{'-'.join(map(str, args.gpus))}_{args.stamp}"
    if (output_root / "COMPLETED.txt").is_file():
        raise FileExistsError(f"completed shard run already exists: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "RUNNING.txt").write_text(
        f"status=running\nstarted_at={now()}\ngpus={','.join(map(str,args.gpus))}\n"
        f"shards={args.shards}\ncheckpoint={checkpoint}\nresume_json={partial_json}\n",
        encoding="utf-8",
    )

    # Dataset length is obtained by each pinned task worker and reported in its receipt.
    # The documented HellaSwag validation set is partitioned evenly into contiguous ranges.
    # Use the frozen dataset size in the runner argument and verify it in every receipt.
    total_docs = args.expected_docs
    jobs: list[tuple[subprocess.Popen[str], Path, Path]] = []
    started = time.monotonic()
    try:
        for index, gpu in enumerate(args.gpus):
            start = total_docs * index // args.shards
            stop = total_docs * (index + 1) // args.shards
            shard_dir = output_root / f"shard_{index}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            output_json = shard_dir / "result.json"
            samples_dir = shard_dir / "samples"
            if output_json.is_file():
                prior = read_json(output_json)
                if (
                    prior.get("status") == "complete"
                    and prior.get("doc_start") == start
                    and prior.get("doc_stop") == stop
                    and prior.get("model_key") == MODEL_KEY
                ):
                    continue
            command = [
                str(PYTHON), "-u", str(Path(__file__).resolve()), "--worker",
                "--gpu", str(gpu), "--checkpoint", str(checkpoint),
                "--doc-start", str(start), "--doc-stop", str(stop),
                "--output-json", str(output_json), "--samples-dir", str(samples_dir),
                "--max-memory-per-gpu", args.max_memory_per_gpu,
            ]
            log_path = shard_dir / "worker.log"
            log = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                cwd=RUNTIME,
                env=configure_env(gpu),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            # Keep a handle to close the parent-side stream after wait.
            jobs.append((process, shard_dir, log_path))

        failures: list[str] = []
        for process, shard_dir, log_path in jobs:
            code = process.wait()
            if code:
                failures.append(f"{shard_dir.name}: exit={code}, log={log_path}")
        if failures:
            raise RuntimeError("HellaSwag shard worker(s) failed: " + "; ".join(failures))

        merged = merge_shards(partial_json, output_root, args.shards, Path(partial["samples_dir"]), total_docs)
        # Reuse the canonical experiment report formatter for consistent task naming and protocol details.
        sys.path.insert(0, str(PROJECT / "code/research_propagation"))
        from run_qwen3_8_27b_spcr_six_tasks_gpu28_20261027 import write_report

        report = write_report(
            args.stamp,
            args.gpus,
            checkpoint,
            quality_summary,
            read_json(quality_summary)["accepted_blocks"],
            merged,
            partial_json,
        )
        # State explicitly that the first five metrics were resumed and only HellaSwag was sharded.
        with report.open("a", encoding="utf-8") as stream:
            stream.write(
                "\nHellaSwag 的 10,042 个验证样本被分为四个连续、互不重叠的文档区间，"
                "分别在物理 GPU 0、1、2、4 上用同一冻结 checkpoint、BF16、batch size 1、"
                "lm-eval 0.4.4、zero-shot 和 acc_norm 指标评测；按每片样本数加权合并。"
                "其余五项使用本轮开始前已完成并通过样本数校验的同配置回执，不重复计算。\n"
            )
        (output_root / "COMPLETED.txt").write_text(
            f"status=complete\ncompleted_at={now()}\nresult={partial_json}\nreport={report}\n",
            encoding="utf-8",
        )
        (output_root / "RUNNING.txt").unlink(missing_ok=True)
        return 0
    except Exception as exc:
        for process, _, _ in jobs:
            if process.poll() is None:
                process.terminate()
        for process, _, _ in jobs:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
        (output_root / "FAILED.txt").write_text(
            f"status=failed\nfailed_at={now()}\nerror={type(exc).__name__}: {exc}\n"
            f"elapsed_seconds={time.monotonic()-started:.3f}\n{traceback.format_exc()}\n",
            encoding="utf-8",
        )
        (output_root / "RUNNING.txt").unlink(missing_ok=True)
        return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 4])
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--expected-docs", type=int, default=10042)
    parser.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--quality-summary", type=Path)
    parser.add_argument("--resume-json", type=Path)
    parser.add_argument("--doc-start", type=int)
    parser.add_argument("--doc-stop", type=int)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--samples-dir", type=Path)
    parser.add_argument("--max-memory-per-gpu", default="64GiB")
    args = parser.parse_args()
    if args.worker:
        if args.gpu is None or args.doc_start is None or args.doc_stop is None or not args.output_json or not args.samples_dir:
            parser.error("worker mode requires --gpu, --doc-start/stop, --output-json, and --samples-dir")
    else:
        if args.quality_summary is None or args.resume_json is None:
            parser.error("parent mode requires --quality-summary and --resume-json")
        if args.shards != len(args.gpus) or not 1 <= args.shards <= 6:
            parser.error("shard count must match the GPU list and be between 1 and 6")
        if len(set(args.gpus)) != len(args.gpus) or any(gpu < 0 or gpu > 7 for gpu in args.gpus):
            parser.error(f"invalid GPU list: {args.gpus}")
    return args


def main() -> int:
    args = parse_args()
    if args.worker:
        run_worker(args)
        return 0
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
