#!/usr/bin/env python3
"""Evaluate canonical MATH-500 Level 5 sample IDs 0..29 in an isolated cache.

Math500Adapter first reformats the full remote dataset into per-level subsets.
This runner filters after that reformat/reindex step, preserving the canonical
Level 5 sample IDs used by the main EvalScope cache.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback


EXPECTED_VERSION = "1.4.1"
EXPECTED_MODEL_ID = "qwen35_rtn_retry1"
EXPECTED_DATASETS = ["arc", "piqa", "math_500", "gpqa_diamond"]
MATH500_DATASET_ID = "AI-ModelScope/MATH-500"
LEVEL5_COUNT = 134
SHARD_COUNT = 30


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cache_path(cache_dir: Path, folder: str) -> Path:
    candidates = sorted((cache_dir / folder / EXPECTED_MODEL_ID).glob("math_500_Level 5.jsonl"))
    if len(candidates) > 1:
        raise RuntimeError(f"Unexpected duplicate Level 5 {folder} caches: {candidates}")
    return candidates[0] if candidates else cache_dir / folder / EXPECTED_MODEL_ID / "math_500_Level 5.jsonl"


def assert_cache(cache_dir: Path, model_path: str) -> dict:
    expected = list(range(SHARD_COUNT))
    pred = cache_path(cache_dir, "predictions")
    review = cache_path(cache_dir, "reviews")
    predictions = read_jsonl(pred)
    reviews = read_jsonl(review)
    pids = [int(row["index"]) for row in predictions]
    rids = [int(row["index"]) for row in reviews]
    if len(predictions) != SHARD_COUNT or sorted(pids) != expected or len(set(pids)) != SHARD_COUNT:
        raise RuntimeError(f"prediction IDs/count mismatch: count={len(predictions)}, ids={sorted(pids)}")
    if len(reviews) != SHARD_COUNT or sorted(rids) != expected or len(set(rids)) != SHARD_COUNT:
        raise RuntimeError(f"review IDs/count mismatch: count={len(reviews)}, ids={sorted(rids)}")
    if set(pids) != set(rids):
        raise RuntimeError("prediction and review IDs differ")
    if any(row.get("model") != model_path for row in predictions):
        raise RuntimeError("prediction cache contains another checkpoint path")
    return {
        "prediction_cache": str(pred),
        "prediction_sha256": sha256(pred),
        "prediction_count": len(predictions),
        "review_cache": str(review),
        "review_sha256": sha256(review),
        "review_count": len(reviews),
        "sample_indices": expected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    parser.add_argument("--resume-partial", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    cache_dir = args.cache_dir.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")
    existing_entries = list(cache_dir.iterdir()) if cache_dir.exists() else []
    if existing_entries and not args.resume_partial:
        raise FileExistsError(f"Cache is not empty; pass --resume-partial after row validation: {cache_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_id") != EXPECTED_MODEL_ID or config.get("datasets") != EXPECTED_DATASETS:
        raise ValueError("RTN model identity or original full-suite dataset list differs")
    if config.get("seed") != 42 or config.get("limit") is not None or config.get("eval_batch_size") != 1:
        raise ValueError("RTN seed/full-split/batch protocol differs")
    if config.get("generation_config") != {"max_tokens": 2048, "do_sample": False}:
        raise ValueError("RTN generation protocol differs")
    if config.get("dataset_hub") != "huggingface" or config.get("evalscope_version") != EXPECTED_VERSION:
        raise ValueError("RTN dataset hub or EvalScope version differs")
    model_path = Path(config["model_args"]["model_path"]).resolve(strict=True)
    if Path(config["model"]).resolve(strict=True) != model_path:
        raise ValueError("RTN config model paths do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16" or config["model_args"].get("enable_thinking") is not False:
        raise ValueError("RTN precision or thinking setting differs")
    weight_index = model_path / "model.safetensors.index.json"
    if weight_index.is_file():
        index = json.loads(weight_index.read_text(encoding="utf-8"))
        weights = [model_path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weights = sorted(model_path.glob("*.safetensors"))
    if not weights or any(not path.is_file() for path in weights):
        raise ValueError("RTN checkpoint weights are missing")
    if max(path.stat().st_mtime_ns for path in weights) > config_path.stat().st_mtime_ns:
        raise ValueError("RTN checkpoint changed after original EvalScope config")

    existing_pred = cache_path(cache_dir, "predictions")
    partial_rows = read_jsonl(existing_pred)
    partial_ids = [int(row["index"]) for row in partial_rows]
    if existing_entries:
        allowed = set(range(SHARD_COUNT))
        if not args.resume_partial or not existing_pred.is_file():
            raise RuntimeError("Non-empty cache is not the expected resumable prediction cache")
        if len(partial_ids) != len(set(partial_ids)) or not set(partial_ids).issubset(allowed):
            raise RuntimeError(f"Resumable prediction IDs are invalid: {partial_ids}")
        if any(row.get("model") != str(model_path) for row in partial_rows):
            raise RuntimeError("Resumable prediction cache contains a different checkpoint")
        if any(p.is_file() and p != existing_pred for p in cache_dir.rglob("*") if p.is_file()):
            raise RuntimeError("Unexpected extra files exist in resumable cache")

    version = importlib.metadata.version("evalscope")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {version}")
    free = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    free_mib = int(free)
    if free_mib < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free_mib} MiB free, below {args.minimum_free_mib}")

    state = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu": args.gpu,
        "gpu_free_mib_at_start": free_mib,
        "minimum_free_mib": args.minimum_free_mib,
        "evalscope_version": version,
        "original_config": str(config_path),
        "original_config_sha256": sha256(config_path),
        "model_id": EXPECTED_MODEL_ID,
        "model_path": str(model_path),
        "dataset": "math_500",
        "subset": "Level 5",
        "level5_count": LEVEL5_COUNT,
        "shard_rule": "post-Math500Adapter.load_dataset subset reindex: canonical sample.id 0..29",
        "filter_stage": "after Math500Adapter.load_dataset returns the Level 5 DatasetDict",
        "shard_count": SHARD_COUNT,
        "seed": 42,
        "eval_batch_size": 1,
        "generation_config": config["generation_config"],
        "isolated_cache_dir": str(cache_dir),
        "resumed_partial_prediction_count": len(partial_rows),
        "resumed_partial_prediction_indices": partial_ids,
        "partial_metric_published": False,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        from evalscope import TaskConfig, run_task
        from evalscope.benchmarks.math_500.math_500_adapter import Math500Adapter

        original_load_dataset = Math500Adapter.load_dataset
        selected_calls = 0

        def load_level5_prefix(adapter):
            nonlocal selected_calls
            dataset_dict = original_load_dataset(adapter)
            if adapter.dataset_id != MATH500_DATASET_ID or list(adapter.subset_list) != ["Level 5"]:
                raise RuntimeError(
                    f"Unexpected Math500Adapter identity/subsets before inference: "
                    f"{adapter.dataset_id!r} / {adapter.subset_list!r}"
                )
            selected_calls += 1
            level5 = dataset_dict["Level 5"]
            samples = list(level5)
            ids = [int(sample.id) for sample in samples]
            if len(samples) != LEVEL5_COUNT or ids != list(range(LEVEL5_COUNT)):
                raise RuntimeError(f"Expected reindexed Level 5 IDs 0..133; got {len(samples)} / {ids[:10]}")
            selected = level5.filter(lambda sample: int(sample.id) < SHARD_COUNT)
            selected_ids = [int(sample.id) for sample in selected]
            if selected_ids != list(range(SHARD_COUNT)):
                raise RuntimeError(f"Post-reformat prefix filter produced wrong IDs: {selected_ids}")
            dataset_dict["Level 5"] = selected
            return dataset_dict

        Math500Adapter.load_dataset = load_level5_prefix
        task = TaskConfig(
            model=config["model"],
            model_id=EXPECTED_MODEL_ID,
            model_args=config["model_args"],
            eval_type=config["eval_type"],
            datasets=["math_500"],
            dataset_args={"math_500": {"subset_list": ["Level 5"]}},
            dataset_hub=config["dataset_hub"],
            generation_config=config["generation_config"],
            eval_batch_size=1,
            limit=None,
            seed=42,
            use_sandbox=config.get("use_sandbox", False),
            no_timestamp=True,
            work_dir=str(cache_dir),
            use_cache=str(cache_dir),
            evalscope_version=EXPECTED_VERSION,
        )
        run_task(task)
        if selected_calls != 1:
            raise RuntimeError(f"Expected one Math500Adapter post-reformat filter call, got {selected_calls}")
        evidence = assert_cache(cache_dir, str(model_path))
        report_path = cache_dir / "reports" / EXPECTED_MODEL_ID / "math_500.json"
        if not report_path.is_file():
            raise RuntimeError(f"Missing isolated partial report: {report_path}")
        state.update({
            "status": "complete",
            "ended_at": now(),
            "filter_calls": selected_calls,
            "cache_evidence": evidence,
            "partial_report": str(report_path),
            "partial_report_sha256": sha256(report_path),
        })
        receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "complete", "cache_evidence": evidence}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        state.update({"status": "failed", "ended_at": now(), "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
