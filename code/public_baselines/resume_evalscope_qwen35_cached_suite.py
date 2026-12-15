#!/usr/bin/env python3
"""Safely resume the unfinished AutoRound/QDQ Qwen3.5-9B EvalScope suites."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_VERSION = "1.4.1"
EXPECTED_DATASETS = ["arc", "piqa", "math_500", "gpqa_diamond"]
EXPECTED_ARC_SUBSETS = ["ARC-Challenge", "ARC-Easy"]
EXPECTED_MODELS = {
    "qwen35_autoround_retry1": {
        "config": ROOT / "code/public_baselines/results/qwen35_9b_evalscope_autoround_retry1_20261011-2245/evalscope_config.json",
        "checkpoint": ROOT / "code/public_baselines/results/qwen35_9b_autoround_w3g128_20261001-2200/model",
        "objective": "mse",
    },
    "qwen35_qdq_retry1": {
        "config": ROOT / "code/public_baselines/results/qwen35_9b_evalscope_qdq_retry1_20261011-2245/evalscope_config.json",
        "checkpoint": ROOT / "code/public_baselines/results/qwen35_9b_qdq_w3g128_20261002-011000/model",
        "objective": "dist_overlap",
    },
}
EXPECTED_FILES = {
    "arc": {"arc_ARC-Challenge.jsonl": 1172, "arc_ARC-Easy.jsonl": 2376},
    "piqa": {"piqa_default.jsonl": 1838},
    "math_500": {
        "math_500_Level 1.jsonl": 43,
        "math_500_Level 2.jsonl": 90,
        "math_500_Level 3.jsonl": 105,
        "math_500_Level 4.jsonl": 128,
        "math_500_Level 5.jsonl": 134,
    },
    "gpqa_diamond": {"gpqa_diamond_default.jsonl": 198},
}
EXPECTED_REPORT_COUNTS = {"arc": 3548, "piqa": 1838, "math_500": 500, "gpqa_diamond": 198}


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rooted_path(value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve(strict=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_partial_cache(path: Path, count: int, model_path: str | None = None) -> dict:
    if not path.exists():
        return {"rows": 0, "sha256": None}
    rows = read_jsonl(path)
    ids = [int(row["index"]) for row in rows]
    if len(ids) != len(set(ids)) or any(index < 0 or index >= count for index in ids):
        raise RuntimeError(f"Invalid or duplicate sample indexes in {path}")
    if model_path is not None and any(row.get("model") != model_path for row in rows):
        raise RuntimeError(f"Prediction cache checkpoint differs: {path}")
    if len(rows) > count:
        raise RuntimeError(f"Cache exceeds expected sample count in {path}")
    return {"rows": len(rows), "sha256": sha256(path)}


def validate_config(config_path: Path, receipt_path: Path) -> tuple[dict, Path, Path, dict]:
    config_path = config_path.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_id = config.get("model_id")
    if model_id not in EXPECTED_MODELS:
        raise ValueError(f"Model is not an approved cached resume target: {model_id!r}")
    expected = EXPECTED_MODELS[model_id]
    if config_path != expected["config"].resolve(strict=True):
        raise ValueError("Config path does not match the approved cached suite")
    if config.get("datasets") != EXPECTED_DATASETS or "math_qa" in config.get("datasets", []):
        raise ValueError(f"Unexpected dataset list (MathQA is excluded): {config.get('datasets')!r}")
    if config.get("dataset_args", {}).get("arc", {}).get("subset_list") != EXPECTED_ARC_SUBSETS:
        raise ValueError("ARC subsets differ from the original full-split suite")
    if config.get("seed") != 42 or config.get("limit") is not None:
        raise ValueError("Expected the original seed-42 full-split evaluation")
    if config.get("eval_batch_size") != 1:
        raise ValueError("Evaluation batch size differs from the original suite")
    if config.get("generation_config") != {"max_tokens": 2048, "do_sample": False}:
        raise ValueError("Expected deterministic generation with max_tokens=2048")
    if config.get("evalscope_version") != EXPECTED_VERSION or config.get("dataset_hub") != "huggingface":
        raise ValueError("EvalScope version or dataset hub differs from the original suite")
    if config.get("model_args", {}).get("precision") != "bfloat16":
        raise ValueError("Expected BF16 model loading")
    if config.get("model_args", {}).get("enable_thinking") is not False:
        raise ValueError("Expected thinking mode to be disabled")

    model_path = rooted_path(config["model_args"]["model_path"])
    if model_path != expected["checkpoint"].resolve(strict=True):
        raise ValueError("Checkpoint path does not match the approved model")
    if rooted_path(config["model"]) != model_path:
        raise ValueError("model and model_args.model_path resolve differently")
    model_config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    quant = model_config.get("quantization_config", {})
    if quant.get("bits", quant.get("w_bit")) != 3 or quant.get("group_size") != 128:
        raise ValueError("Checkpoint is not W3/G128")
    if quant.get("quantization_objective") != expected["objective"]:
        raise ValueError("Checkpoint quantization objective differs from the approved method")
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite receipt: {receipt_path}")

    output_dir = config_path.parent
    before = {}
    for folder in ("predictions", "reviews"):
        for dataset, files in EXPECTED_FILES.items():
            for filename, count in files.items():
                path = output_dir / folder / model_id / filename
                before[f"{folder}/{filename}"] = validate_partial_cache(
                    path, count, str(model_path) if folder == "predictions" else None
                )
    return config, output_dir, model_path, before


def validate_completed(output_dir: Path, model_id: str, model_path: Path) -> dict:
    artifacts = {}
    for folder in ("predictions", "reviews"):
        for dataset, files in EXPECTED_FILES.items():
            for filename, expected_count in files.items():
                path = output_dir / folder / model_id / filename
                if not path.is_file():
                    raise RuntimeError(f"Missing completed cache: {path}")
                rows = read_jsonl(path)
                ids = [int(row["index"]) for row in rows]
                if len(rows) != expected_count or sorted(ids) != list(range(expected_count)):
                    raise RuntimeError(f"Incomplete cache {path}: {len(rows)}/{expected_count}")
                if folder == "predictions" and any(row.get("model") != str(model_path) for row in rows):
                    raise RuntimeError(f"Prediction cache checkpoint differs: {path}")
                artifacts[f"{folder}/{filename}"] = {"rows": len(rows), "sha256": sha256(path)}

    reports = {}
    report_dir = output_dir / "reports" / model_id
    for dataset, expected_count in EXPECTED_REPORT_COUNTS.items():
        path = report_dir / f"{dataset}.json"
        if not path.is_file():
            raise RuntimeError(f"Missing final report: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report.get("metrics", [])
        if not metrics or metrics[0].get("num") != expected_count:
            raise RuntimeError(f"Incomplete {dataset} report")
        reports[dataset] = {
            "samples": expected_count,
            "score": metrics[0].get("score"),
            "sha256": sha256(path),
        }
    return {"reports": reports, "cache_artifacts": artifacts}


def write_receipt(path: Path, receipt: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    receipt_path = args.receipt.resolve()
    config_path = args.config.resolve(strict=True)
    config, output_dir, model_path, initial_cache = validate_config(config_path, receipt_path)
    actual_version = importlib.metadata.version("evalscope")
    if actual_version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {actual_version}")
    if args.validate_only:
        print(json.dumps({"valid": True, "model_id": config["model_id"], "model_path": str(model_path),
                          "datasets": config["datasets"], "output_dir": str(output_dir),
                          "gpu": args.gpu, "math_qa_included": False}, indent=2))
        return 0

    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly the requested physical GPU")
    free = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0])
    if free < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free} MiB free; need {args.minimum_free_mib} MiB")
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "python" in cmdline and (str(config_path) in cmdline or str(output_dir) in cmdline):
            raise RuntimeError(f"Another process already references this cached suite (PID {proc.name})")

    receipt = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "physical_gpu": args.gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_free_mib_at_start": free,
        "evalscope_version": actual_version,
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "output_dir": str(output_dir),
        "model_id": config["model_id"],
        "model_path": str(model_path),
        "datasets": config["datasets"],
        "math_qa_included": False,
        "seed": config["seed"],
        "eval_batch_size": config["eval_batch_size"],
        "generation_config": config["generation_config"],
        "initial_cache": initial_cache,
    }
    write_receipt(receipt_path, receipt)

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
        receipt.update(validate_completed(output_dir, config["model_id"], model_path))
        receipt.update({"status": "complete", "ended_at": now(), "result_summary": str(result)})
        write_receipt(receipt_path, receipt)
        return 0
    except BaseException as exc:
        receipt.update({"status": "failed", "ended_at": now(),
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
        write_receipt(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
