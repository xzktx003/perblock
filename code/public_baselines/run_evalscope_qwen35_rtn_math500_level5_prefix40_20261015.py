#!/usr/bin/env python3
"""Evaluate RTN MATH-500 Level 5 sample IDs 0..39 into an isolated cache.

The cache is not merged into the canonical RTN run until a separate guarded
merge verifies that the main evaluator is still on Level 4. This runner never
publishes a partial metric.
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
import traceback


EXPECTED_VERSION = "1.4.1"
EXPECTED_MODEL_ID = "qwen35_rtn_retry1"
EXPECTED_DATASETS = ["arc", "piqa", "math_500", "gpqa_diamond"]
EXPECTED_LEVEL5_COUNT = 134
SHARD_COUNT = 40
MATH500_DATASET_ID = "AI-ModelScope/MATH-500"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def assert_rows(cache_dir: Path, model_id: str, model_path: str) -> dict:
    pred = cache_dir / "predictions" / model_id / "math_500_Level 5.jsonl"
    review = cache_dir / "reviews" / model_id / "math_500_Level 5.jsonl"
    predictions = read_jsonl(pred)
    reviews = read_jsonl(review)
    expected = list(range(SHARD_COUNT))
    pids = [int(row["index"]) for row in predictions]
    rids = [int(row["index"]) for row in reviews]
    if len(predictions) != SHARD_COUNT or sorted(pids) != expected or len(set(pids)) != SHARD_COUNT:
        raise RuntimeError(f"prediction indices/count mismatch: {len(predictions)} rows, {sorted(pids)}")
    if len(reviews) != SHARD_COUNT or sorted(rids) != expected or len(set(rids)) != SHARD_COUNT:
        raise RuntimeError(f"review indices/count mismatch: {len(reviews)} rows, {sorted(rids)}")
    if any(row.get("model") != model_path for row in predictions):
        raise RuntimeError("prediction cache contains a different model path")
    if set(pids) != set(rids):
        raise RuntimeError("prediction and review sample indices differ")
    for row in reviews:
        score = row.get("sample_score", {}).get("score", {}).get("value", {}).get("acc")
        if score not in (0, 1, 0.0, 1.0):
            raise RuntimeError(f"unexpected MATH-500 accuracy value at index {row.get('index')}: {score}")
    return {
        "prediction_cache": str(pred),
        "prediction_sha256": sha256(pred),
        "review_cache": str(review),
        "review_sha256": sha256(review),
        "prediction_count": len(predictions),
        "review_count": len(reviews),
        "sample_indices": expected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Original full-suite RTN EvalScope config")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Isolated EvalScope output/cache directory")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    cache_dir = args.cache_dir.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")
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
        raise ValueError("RTN model paths do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16" or config["model_args"].get("enable_thinking") is not False:
        raise ValueError("RTN precision or thinking setting differs")
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weights = [model_path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weights = sorted(model_path.glob("*.safetensors"))
    if not weights or any(not path.is_file() for path in weights):
        raise ValueError("RTN checkpoint weights are missing")
    if max(path.stat().st_mtime_ns for path in weights) > config_path.stat().st_mtime_ns:
        raise ValueError("RTN checkpoint changed after the original EvalScope config")

    canonical_dir = config_path.parent
    canonical_pred = canonical_dir / "predictions" / EXPECTED_MODEL_ID / "math_500_Level 5.jsonl"
    canonical_review = canonical_dir / "reviews" / EXPECTED_MODEL_ID / "math_500_Level 5.jsonl"
    if canonical_pred.exists() or canonical_review.exists():
        raise FileExistsError("Canonical Level 5 cache already exists; refusing a parallel shard")
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise FileExistsError(f"Isolated cache directory is not empty: {cache_dir}")

    actual_version = importlib.metadata.version("evalscope")
    if actual_version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {actual_version}")
    gpu_query = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    free_mib = int(gpu_query)
    if free_mib < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free_mib} MiB free, below {args.minimum_free_mib} MiB")

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "physical_gpu": args.gpu,
        "gpu_free_mib_at_start": free_mib,
        "minimum_free_mib": args.minimum_free_mib,
        "evalscope_version": actual_version,
        "original_config": str(config_path),
        "original_config_sha256": sha256(config_path),
        "canonical_output_dir": str(canonical_dir),
        "isolated_cache_dir": str(cache_dir),
        "model_id": EXPECTED_MODEL_ID,
        "model_path": str(model_path),
        "dataset": "math_500",
        "subset": "Level 5",
        "full_subset_count": EXPECTED_LEVEL5_COUNT,
        "shard_rule": "original sample ids 0..39 (inclusive lower, exclusive upper)",
        "shard_count": SHARD_COUNT,
        "seed": 42,
        "eval_batch_size": 1,
        "generation_config": config["generation_config"],
        "canonical_level5_cache_absent_at_start": True,
        "publication": "none; partial cache only, final metrics come from complete main RTN suite",
    }
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        from evalscope import TaskConfig, run_task
        from evalscope.api.dataset.loader import RemoteDataLoader

        original_load = RemoteDataLoader.load
        selected_loader_calls = 0

        def load_prefix40(loader):
            nonlocal selected_loader_calls
            dataset = original_load(loader)
            if loader.data_id_or_path == MATH500_DATASET_ID and loader.subset == "Level 5":
                selected_loader_calls += 1
                samples = list(dataset)
                sample_ids = [int(sample.id) for sample in samples]
                if len(samples) != EXPECTED_LEVEL5_COUNT or sample_ids != list(range(EXPECTED_LEVEL5_COUNT)):
                    raise RuntimeError(
                        f"Expected canonical Level 5 ids 0..133, got {len(samples)} samples and ids {sample_ids[:8]}..."
                    )
                dataset = dataset.filter(lambda sample: int(sample.id) < SHARD_COUNT)
                shard_ids = [int(sample.id) for sample in dataset]
                if shard_ids != list(range(SHARD_COUNT)):
                    raise RuntimeError(f"Prefix filter changed sample ids: {shard_ids}")
            return dataset

        RemoteDataLoader.load = load_prefix40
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
        if selected_loader_calls != 1:
            raise RuntimeError(f"Expected one Level 5 loader call, got {selected_loader_calls}")
        cache_evidence = assert_rows(cache_dir, EXPECTED_MODEL_ID, str(model_path))
        report_path = cache_dir / "reports" / EXPECTED_MODEL_ID / "math_500.json"
        if not report_path.is_file():
            raise RuntimeError(f"Missing isolated partial report: {report_path}")
        receipt.update({
            "status": "complete",
            "ended_at": now(),
            "selected_loader_calls": selected_loader_calls,
            "cache_evidence": cache_evidence,
            "partial_report": str(report_path),
            "partial_report_sha256": sha256(report_path),
        })
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "cache_evidence": cache_evidence}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        receipt.update({"status": "failed", "ended_at": now(), "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
