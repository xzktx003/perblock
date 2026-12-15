#!/usr/bin/env python3
"""Resume only the remaining RTN GPQA-Diamond samples from EvalScope cache.

This task is deliberately split from the active MATH-500 continuation. Both
workers use the same immutable model/config identity and cache directory, but
write distinct benchmark prediction and report files.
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
import sys
import traceback


EXPECTED_VERSION = "1.4.1"
EXPECTED_MODEL_ID = "qwen35_rtn_retry1"
EXPECTED_DATASETS = ["arc", "piqa", "math_500", "gpqa_diamond"]
EXPECTED_GPQA_SAMPLES = 198


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prediction_file(output_dir: Path, model_id: str) -> Path:
    candidates = sorted((output_dir / "predictions" / model_id).glob("gpqa_diamond_*.jsonl"))
    if len(candidates) > 1:
        raise RuntimeError(f"Expected one GPQA cache file, found: {candidates}")
    return candidates[0] if candidates else output_dir / "predictions" / model_id / "gpqa_diamond_default.jsonl"


def read_cached_predictions(path: Path) -> tuple[int, set[int]]:
    indexes: set[int] = set()
    lines = 0
    if not path.is_file():
        return lines, indexes
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            lines += 1
            indexes.add(int(item["index"]))
    return lines, indexes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    output_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_id") != EXPECTED_MODEL_ID:
        raise ValueError(f"Unexpected model ID: {config.get('model_id')!r}")
    if config.get("datasets") != EXPECTED_DATASETS:
        raise ValueError(f"Unexpected original dataset suite: {config.get('datasets')!r}")
    if config.get("seed") != 42 or config.get("limit") is not None:
        raise ValueError("Seed or full-split setting differs from the original evaluation")
    if config.get("eval_batch_size") != 1:
        raise ValueError("Evaluation batch size differs from the original evaluation")
    if config.get("generation_config") != {"max_tokens": 2048, "do_sample": False}:
        raise ValueError("Generation parameters differ from the original evaluation")
    if config.get("dataset_hub") != "huggingface":
        raise ValueError("Dataset source differs from the original evaluation")
    if config.get("evalscope_version") != EXPECTED_VERSION:
        raise ValueError("Recorded EvalScope version differs from the original evaluation")
    model_path = Path(config["model_args"]["model_path"]).resolve(strict=True)
    if Path(config["model"]).resolve(strict=True) != model_path:
        raise ValueError("Model path fields do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16":
        raise ValueError("Model precision differs from the original evaluation")
    if config["model_args"].get("enable_thinking") is not False:
        raise ValueError("Thinking-mode setting differs from the original evaluation")
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_paths = [model_path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weight_paths = sorted(model_path.glob("*.safetensors"))
    if not weight_paths or any(not path.is_file() for path in weight_paths):
        raise ValueError("RTN checkpoint weights are missing")
    if max(path.stat().st_mtime_ns for path in weight_paths) > config_path.stat().st_mtime_ns:
        raise ValueError("RTN checkpoint changed after the original EvalScope config was written")
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")

    actual_version = importlib.metadata.version("evalscope")
    if actual_version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {actual_version}")

    cache_path = prediction_file(output_dir, EXPECTED_MODEL_ID)
    cached_lines, cached_indexes = read_cached_predictions(cache_path)
    if cached_lines != len(cached_indexes):
        raise RuntimeError("Existing GPQA prediction cache has duplicate sample indexes")
    if cached_lines > EXPECTED_GPQA_SAMPLES:
        raise RuntimeError(f"GPQA cache exceeds full split ({cached_lines}/{EXPECTED_GPQA_SAMPLES})")
    if cached_lines == EXPECTED_GPQA_SAMPLES:
        raise RuntimeError(f"GPQA cache is already complete ({cached_lines}/{EXPECTED_GPQA_SAMPLES})")

    state = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "evalscope_version": actual_version,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "resume_cache_dir": str(output_dir),
        "model_id": EXPECTED_MODEL_ID,
        "model_path": str(model_path),
        "original_dataset_suite": EXPECTED_DATASETS,
        "datasets_this_worker": ["gpqa_diamond"],
        "seed": config["seed"],
        "eval_batch_size": config["eval_batch_size"],
        "limit": config["limit"],
        "generation_config": config["generation_config"],
        "cached_predictions_before": cached_lines,
        "cached_index_count_before": len(cached_indexes),
        "expected_remaining_samples": EXPECTED_GPQA_SAMPLES - cached_lines,
        "prediction_cache": str(cache_path),
        "expected_samples": EXPECTED_GPQA_SAMPLES,
    }
    if args.validate_only:
        state["status"] = "validated"
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        from evalscope import TaskConfig, run_task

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
            limit=config["limit"],
            seed=config["seed"],
            use_sandbox=config.get("use_sandbox", False),
            no_timestamp=True,
            work_dir=str(output_dir),
            use_cache=str(output_dir),
        )
        result = run_task(task)
        final_lines, final_indexes = read_cached_predictions(cache_path)
        report_path = output_dir / "reports" / EXPECTED_MODEL_ID / "gpqa_diamond.json"
        if final_lines != EXPECTED_GPQA_SAMPLES or len(final_indexes) != EXPECTED_GPQA_SAMPLES:
            raise RuntimeError(
                f"Incomplete/duplicate GPQA cache: lines={final_lines}, unique={len(final_indexes)}, "
                f"expected={EXPECTED_GPQA_SAMPLES}"
            )
        if not report_path.is_file():
            raise RuntimeError(f"Missing GPQA report: {report_path}")
        state.update({
            "status": "complete",
            "ended_at": now(),
            "cached_predictions_after": final_lines,
            "cached_index_count_after": len(final_indexes),
            "report_path": str(report_path),
            "report_sha256": sha256(report_path),
            "result": result,
        })
        receipt_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    sys.exit(main())
