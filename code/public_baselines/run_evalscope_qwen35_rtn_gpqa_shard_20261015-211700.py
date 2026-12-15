#!/usr/bin/env python3
"""Evaluate one parity shard of the full, fixed-seed RTN GPQA-Diamond split.

Each shard loads and seeds the same original dataset before filtering by the
canonical EvalScope sample id. Results stay in an isolated cache until the
guarded merger combines both complete shards.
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
EXPECTED_GPQA_SAMPLES = 198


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
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def cache_file(cache_dir: Path, folder: str) -> Path:
    candidates = sorted((cache_dir / folder / EXPECTED_MODEL_ID).glob("gpqa_diamond_*.jsonl"))
    if len(candidates) > 1:
        raise RuntimeError(f"Expected one GPQA {folder} cache file, found: {candidates}")
    return candidates[0] if candidates else cache_dir / folder / EXPECTED_MODEL_ID / "gpqa_diamond_default.jsonl"


def assert_shard(cache_dir: Path, model_path: str, parity: int) -> dict:
    expected = list(range(parity, EXPECTED_GPQA_SAMPLES, 2))
    pred_path = cache_file(cache_dir, "predictions")
    review_path = cache_file(cache_dir, "reviews")
    predictions = read_jsonl(pred_path)
    reviews = read_jsonl(review_path)
    pred_ids = [int(row["index"]) for row in predictions]
    review_ids = [int(row["index"]) for row in reviews]
    if len(predictions) != len(expected) or sorted(pred_ids) != expected or len(set(pred_ids)) != len(expected):
        raise RuntimeError(f"prediction shard mismatch: count={len(predictions)}, ids={sorted(pred_ids)}")
    if len(reviews) != len(expected) or sorted(review_ids) != expected or len(set(review_ids)) != len(expected):
        raise RuntimeError(f"review shard mismatch: count={len(reviews)}, ids={sorted(review_ids)}")
    if set(pred_ids) != set(review_ids):
        raise RuntimeError("prediction and review sample ids differ")
    if any(row.get("model") != model_path for row in predictions):
        raise RuntimeError("prediction shard contains a different model path")
    return {
        "prediction_cache": str(pred_path),
        "prediction_sha256": sha256(pred_path),
        "review_cache": str(review_path),
        "review_sha256": sha256(review_path),
        "prediction_count": len(predictions),
        "review_count": len(reviews),
        "sample_indices": expected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--parity", type=int, choices=(0, 1), required=True)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    cache_dir = args.cache_dir.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")
    if cache_dir.exists() and any(cache_dir.iterdir()):
        raise FileExistsError(f"Isolated cache is not empty: {cache_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_id") != EXPECTED_MODEL_ID or config.get("datasets") != EXPECTED_DATASETS:
        raise ValueError("RTN model identity or original full-suite dataset list differs")
    if config.get("seed") != 42 or config.get("limit") is not None or config.get("eval_batch_size") != 1:
        raise ValueError("RTN seed/full-split/batch protocol differs")
    if config.get("generation_config") != {"max_tokens": 2048, "do_sample": False}:
        raise ValueError("RTN generation parameters differ")
    if config.get("dataset_hub") != "huggingface" or config.get("evalscope_version") != EXPECTED_VERSION:
        raise ValueError("RTN dataset source or EvalScope version differs")
    model_path = Path(config["model_args"]["model_path"]).resolve(strict=True)
    if Path(config["model"]).resolve(strict=True) != model_path:
        raise ValueError("RTN model path fields do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16" or config["model_args"].get("enable_thinking") is not False:
        raise ValueError("RTN precision or thinking-mode setting differs")
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_paths = [model_path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weight_paths = sorted(model_path.glob("*.safetensors"))
    if not weight_paths or any(not path.is_file() for path in weight_paths):
        raise ValueError("RTN checkpoint weights are missing")
    if max(path.stat().st_mtime_ns for path in weight_paths) > config_path.stat().st_mtime_ns:
        raise ValueError("RTN checkpoint changed after original EvalScope config was written")

    version = importlib.metadata.version("evalscope")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {version}")

    gpu_query = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    free_mib = int(gpu_query)
    if free_mib < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free_mib} MiB free, below {args.minimum_free_mib}")

    state = {
        "status": "validated" if args.validate_only else "running",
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
        "dataset": "gpqa_diamond",
        "dataset_rows": EXPECTED_GPQA_SAMPLES,
        "shard_rule": "canonical EvalScope sample.id % 2 == parity, after loading full split with seed 42",
        "parity": args.parity,
        "shard_count": len(range(args.parity, EXPECTED_GPQA_SAMPLES, 2)),
        "seed": 42,
        "eval_batch_size": 1,
        "generation_config": config["generation_config"],
        "isolated_cache_dir": str(cache_dir),
        "publication": "none; merge both complete shards before the main suite reads GPQA",
    }
    if args.validate_only:
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        from evalscope import TaskConfig, run_task
        from evalscope.api.dataset.loader import RemoteDataLoader

        original_load = RemoteDataLoader.load
        selected_calls = 0

        def load_gpqa_parity(loader):
            nonlocal selected_calls
            dataset = original_load(loader)
            dataset_name = str(getattr(loader, "data_id_or_path", "")).lower()
            if "gpqa" in dataset_name:
                selected_calls += 1
                samples = list(dataset)
                sample_ids = [int(sample.id) for sample in samples]
                if len(samples) != EXPECTED_GPQA_SAMPLES or sample_ids != list(range(EXPECTED_GPQA_SAMPLES)):
                    raise RuntimeError(
                        f"Expected canonical GPQA ids 0..197 after seed-42 load; got count={len(samples)}, "
                        f"ids_head={sample_ids[:10]}"
                    )
                dataset = dataset.filter(lambda sample: int(sample.id) % 2 == args.parity)
                shard_ids = [int(sample.id) for sample in dataset]
                expected = list(range(args.parity, EXPECTED_GPQA_SAMPLES, 2))
                if shard_ids != expected:
                    raise RuntimeError(f"GPQA parity filter changed ids: {shard_ids[:10]} ...")
            return dataset

        RemoteDataLoader.load = load_gpqa_parity
        task = TaskConfig(
            model=config["model"],
            model_id=EXPECTED_MODEL_ID,
            model_args=config["model_args"],
            eval_type=config["eval_type"],
            datasets=["gpqa_diamond"],
            dataset_args={},
            dataset_hub=config["dataset_hub"],
            generation_config=config["generation_config"],
            eval_batch_size=config["eval_batch_size"],
            limit=None,
            seed=42,
            use_sandbox=config.get("use_sandbox", False),
            no_timestamp=True,
            work_dir=str(cache_dir),
            use_cache=str(cache_dir),
        )
        result = run_task(task)
        if selected_calls != 1:
            raise RuntimeError(f"Expected one GPQA loader call, got {selected_calls}")
        evidence = assert_shard(cache_dir, str(model_path), args.parity)
        report_path = cache_dir / "reports" / EXPECTED_MODEL_ID / "gpqa_diamond.json"
        if not report_path.is_file():
            raise RuntimeError(f"Missing partial report: {report_path}")
        state.update({
            "status": "complete",
            "ended_at": now(),
            "selected_loader_calls": selected_calls,
            "cache_evidence": evidence,
            "partial_report": str(report_path),
            "partial_report_sha256": sha256(report_path),
            "result": result,
        })
        receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": state["status"], "cache_evidence": evidence}, ensure_ascii=False), flush=True)
        return 0
    except BaseException as exc:
        state.update({
            "status": "failed",
            "ended_at": now(),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
