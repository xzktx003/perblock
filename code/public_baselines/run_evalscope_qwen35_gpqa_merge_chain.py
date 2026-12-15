#!/usr/bin/env python3
"""Run isolated GPQA-Diamond and publish its cache to a live full suite."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback

from merge_evalscope_qwen35_gpqa_cache import (
    DATASET,
    EXPECTED_GENERATION,
    EXPECTED_VERSION,
    normalized_model_path,
    validate_configs,
    validate_main_stage,
)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_receipt(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--main-pid", type=int, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    runner = repo_root / "code" / "public_baselines" / "run_evalscope_qwen35.py"
    merger = repo_root / "code" / "public_baselines" / "merge_evalscope_qwen35_gpqa_cache.py"
    output_dir = args.output_dir.resolve()
    main_dir = args.main_output_dir.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite chain receipt: {receipt_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly the requested physical GPU")

    main_config = json.loads((main_dir / "evalscope_config.json").read_text(encoding="utf-8"))
    model_path = args.model.resolve(strict=True)
    if normalized_model_path(main_config) != model_path or main_config.get("model_id") != args.model_id:
        raise RuntimeError("Requested model does not match the active full-suite configuration")
    if DATASET not in main_config.get("datasets", []):
        raise RuntimeError("GPQA-Diamond is not part of the active full-suite dataset list")
    if main_config.get("generation_config") != EXPECTED_GENERATION:
        raise RuntimeError("The active full-suite max_tokens/decoding protocol differs")
    validate_main_stage(args.main_pid, args.main_log.resolve(strict=True))
    version = importlib.metadata.version("evalscope")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {version}")

    free = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0])
    if free < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free} MiB free; need {args.minimum_free_mib} MiB")

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = receipt_path.with_name("worker_stdout.log")
    merge_stdout_path = receipt_path.with_name("merge_stdout.log")
    receipt = {
        "status": "running",
        "started_at": now(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "physical_gpu": args.gpu,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_free_mib_at_start": free,
        "model_id": args.model_id,
        "model_path": str(model_path),
        "dataset": DATASET,
        "output_dir": str(output_dir),
        "main_output_dir": str(main_dir),
        "main_pid": args.main_pid,
        "generation_config": EXPECTED_GENERATION,
        "seed": 42,
        "eval_batch_size": 1,
        "evalscope_version": version,
        "math_qa_included": False,
        "worker_stdout": str(stdout_path),
    }
    write_receipt(receipt_path, receipt)

    command = [
        sys.executable, "-u", str(runner),
        "--model", str(model_path),
        "--model-id", args.model_id,
        "--output-dir", str(output_dir),
        "--datasets", DATASET,
        "--max-tokens", str(EXPECTED_GENERATION["max_tokens"]),
        "--eval-batch-size", "1",
        "--dataset-hub", "huggingface",
    ]
    receipt["worker_command"] = command
    write_receipt(receipt_path, receipt)

    try:
        with stdout_path.open("w", encoding="utf-8") as stdout:
            result = subprocess.run(command, cwd=repo_root, stdout=stdout, stderr=subprocess.STDOUT, check=False)
        receipt["worker_exit_code"] = result.returncode
        if result.returncode != 0:
            receipt.update({"status": "worker_failed", "ended_at": now()})
            write_receipt(receipt_path, receipt)
            return result.returncode or 1

        source_config = json.loads((output_dir / "evalscope_config.json").read_text(encoding="utf-8"))
        validate_configs(source_config, main_config)
        merge_receipt = receipt_path.with_name("merge_receipt.json")
        merge_command = [
            sys.executable, str(merger),
            "--source-output-dir", str(output_dir),
            "--main-output-dir", str(main_dir),
            "--main-pid", str(args.main_pid),
            "--main-log", str(args.main_log.resolve(strict=True)),
            "--receipt", str(merge_receipt),
        ]
        with merge_stdout_path.open("w", encoding="utf-8") as stdout:
            merged = subprocess.run(merge_command, cwd=repo_root, stdout=stdout, stderr=subprocess.STDOUT, check=False)
        receipt["merge_exit_code"] = merged.returncode
        receipt["merge_receipt"] = str(merge_receipt)
        receipt["merge_stdout"] = str(merge_stdout_path)
        receipt.update({
            "status": "complete_cache_merged" if merged.returncode == 0 else "worker_complete_merge_deferred",
            "ended_at": now(),
        })
        write_receipt(receipt_path, receipt)
        return 0 if merged.returncode == 0 else 2
    except BaseException as exc:
        receipt.update({
            "status": "failed",
            "ended_at": now(),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        write_receipt(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
