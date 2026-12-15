#!/usr/bin/env python3
"""Resume the frozen Qwen3.5-9B GPTQModel EvalScope suite from its cache."""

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
EXPECTED_MODEL_ID = "qwen35_gptqmodel_w3g64"
EXPECTED_VERSION = "1.4.1"
EXPECTED_COUNTS = {"arc": 3548, "piqa": 1838, "math_500": 500, "gpqa_diamond": 198}
ROOT = Path(__file__).resolve().parents[2]


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rooted_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve(strict=True)


def validate_config(config_path: Path, receipt_path: Path) -> tuple[dict, Path, Path]:
    config_path = config_path.resolve(strict=True)
    output_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if config.get("model_id") != EXPECTED_MODEL_ID:
        raise ValueError(f"Unexpected model_id: {config.get('model_id')!r}")
    if config.get("datasets") != EXPECTED_DATASETS or "math_qa" in config.get("datasets", []):
        raise ValueError(f"Unexpected dataset list: {config.get('datasets')!r}")
    if config.get("dataset_args", {}).get("arc", {}).get("subset_list") != EXPECTED_ARC_SUBSETS:
        raise ValueError("ARC subsets differ from the original full-split run")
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

    model_path = rooted_path(config["model_args"]["model_path"])
    if rooted_path(config["model"]) != model_path:
        raise ValueError("Model and model_args.model_path do not resolve to the same checkpoint")
    if config["model_args"].get("precision") != "bfloat16":
        raise ValueError("Model precision differs from the original run")
    if config["model_args"].get("enable_thinking") is not False:
        raise ValueError("Thinking-mode setting differs from the original run")

    model_config_path = model_path / "config.json"
    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    quant = model_config.get("quantization_config", {})
    bits = quant.get("bits", quant.get("w_bit"))
    group_size = quant.get("group_size")
    if bits != 3 or group_size != 64:
        raise ValueError(f"Checkpoint is not GPTQModel W3/G64: bits={bits}, group_size={group_size}")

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

    return config, output_dir, model_path


def validate_reports(output_dir: Path, model_id: str) -> dict[str, dict]:
    report_dir = output_dir / "reports" / model_id
    reports: dict[str, dict] = {}
    for name, expected_count in EXPECTED_COUNTS.items():
        path = report_dir / f"{name}.json"
        if not path.is_file():
            raise RuntimeError(f"EvalScope returned without report: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report.get("metrics", [])
        count = metrics[0].get("num") if metrics else None
        if count != expected_count:
            raise RuntimeError(f"Incomplete {name} report: expected {expected_count}, got {count}")
        reports[name] = {"path": str(path), "score": metrics[0].get("score"), "num": count}
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    receipt_path = args.receipt.resolve()
    config_path = args.config.resolve(strict=True)
    config, output_dir, model_path = validate_config(config_path, receipt_path)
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
            "model_path": str(model_path),
            "datasets": config["datasets"],
            "seed": config["seed"],
            "max_tokens": config["generation_config"]["max_tokens"],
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
        "model_path": str(model_path),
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
            model=str(model_path),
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
        reports = validate_reports(output_dir, config["model_id"])
        receipt.update({"status": "complete", "ended_at": now(), "result": result, "reports": reports})
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        return 0
    except BaseException as exc:
        receipt.update({
            "status": "failed",
            "ended_at": now(),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    sys.exit(main())
