#!/usr/bin/env python3
"""Resume the interrupted Qwen3.5-9B RTN EvalScope run from its sample cache."""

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


EXPECTED_DATASETS = ["arc", "piqa", "math_500", "gpqa_diamond"]
EXPECTED_ARC_SUBSETS = ["ARC-Challenge", "ARC-Easy"]
EXPECTED_MODEL_ID = "qwen35_rtn_retry1"
EXPECTED_VERSION = "1.4.1"


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_config(config_path: Path, receipt_path: Path) -> tuple[dict, Path]:
    config_path = config_path.resolve(strict=True)
    output_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if config.get("model_id") != EXPECTED_MODEL_ID:
        raise ValueError(f"Unexpected model_id: {config.get('model_id')!r}")
    if config.get("datasets") != EXPECTED_DATASETS:
        raise ValueError(f"Unexpected dataset list: {config.get('datasets')!r}")
    if config.get("dataset_args", {}).get("arc", {}).get("subset_list") != EXPECTED_ARC_SUBSETS:
        raise ValueError("ARC subsets differ from the original complete run")
    if config.get("seed") != 42 or config.get("limit") is not None:
        raise ValueError("Seed or full-split limit differs from the original run")
    if config.get("eval_batch_size") != 1:
        raise ValueError("Evaluation batch size differs from the original run")
    if config.get("generation_config") != {"max_tokens": 2048, "do_sample": False}:
        raise ValueError("Generation configuration differs from the original run")
    if config.get("evalscope_version") != EXPECTED_VERSION:
        raise ValueError("Recorded EvalScope version differs from the original run")
    if config.get("dataset_hub") != "huggingface":
        raise ValueError("Dataset hub differs from the original run")

    model_path = Path(config["model_args"]["model_path"]).resolve(strict=True)
    if Path(config["model"]).resolve(strict=True) != model_path:
        raise ValueError("Model and model_args.model_path do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16":
        raise ValueError("Model precision differs from the original run")
    if config["model_args"].get("enable_thinking") is not False:
        raise ValueError("Thinking-mode setting differs from the original run")

    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_paths = [model_path / name for name in sorted(set(index["weight_map"].values()))]
    else:
        weight_paths = sorted(model_path.glob("*.safetensors"))
    if not weight_paths or any(not path.is_file() for path in weight_paths):
        raise ValueError("Checkpoint weight files are missing")
    latest_weight_mtime_ns = max(path.stat().st_mtime_ns for path in weight_paths)
    if latest_weight_mtime_ns > config_path.stat().st_mtime_ns:
        raise ValueError("Checkpoint changed after the original EvalScope config was written")
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite resume receipt: {receipt_path}")

    return config, output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    receipt_path = args.receipt.resolve()
    config_path = args.config.resolve(strict=True)

    config, output_dir = validate_config(config_path, receipt_path)
    actual_version = importlib.metadata.version("evalscope")
    if actual_version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {actual_version}")
    if args.validate_only:
        print(json.dumps({
            "valid": True,
            "evalscope_version": actual_version,
            "config_path": str(config_path),
            "config_sha256": sha256(config_path),
            "resume_cache_dir": str(output_dir),
            "model_id": config["model_id"],
            "model_path": config["model_args"]["model_path"],
            "datasets": config["datasets"],
            "seed": config["seed"],
        }, indent=2))
        return 0

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "evalscope_version": actual_version,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "resume_cache_dir": str(output_dir),
        "model_id": config["model_id"],
        "model_path": config["model_args"]["model_path"],
        "datasets": config["datasets"],
        "seed": config["seed"],
        "eval_batch_size": config["eval_batch_size"],
        "limit": config["limit"],
        "generation_config": config["generation_config"],
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    try:
        from evalscope import TaskConfig, run_task

        task = TaskConfig(
            model=config["model"],
            model_id=config["model_id"],
            model_args=config["model_args"],
            eval_type=config["eval_type"],
            datasets=config["datasets"],
            dataset_args=config["dataset_args"],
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
        required_reports = ["arc.json", "piqa.json", "math_500.json", "gpqa_diamond.json"]
        report_dir = output_dir / "reports" / config["model_id"]
        missing = [name for name in required_reports if not (report_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"EvalScope returned without all reports: {missing}")
        # EvalScope returns Report objects, which are not JSON serializable.
        # Preserve a readable summary instead of failing after a successful run.
        receipt.update({"status": "complete", "ended_at": now(), "result_summary": str(result)})
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0
    except BaseException as exc:
        receipt.update(
            {
                "status": "failed",
                "ended_at": now(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    sys.exit(main())
