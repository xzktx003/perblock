#!/usr/bin/env python3
"""Run or resume one EvalScope dataset, then safely cache it into its full suite."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback

from merge_evalscope_qwen35_dataset_cache import (
    EXPECTED_FILES,
    EXPECTED_GENERATION,
    EXPECTED_VERSION,
    normalized_model_path,
    read_jsonl,
    validate_configs,
    validate_main_stage,
    validate_rows,
)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def child_pythonpath(repo_root: Path, existing: str | None) -> str:
    """Expose project adapters without discarding caller-provided dependencies."""
    entries = [str(repo_root / "code")]
    if existing:
        entries.extend(part for part in existing.split(os.pathsep) if part)
    return os.pathsep.join(entries)


def write_receipt(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def repair_trailing_jsonl(path: Path, valid_ids: range, model_path: str | None = None) -> dict:
    if not path.exists():
        return {"path": str(path), "rows": 0, "repaired": False}
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    parsed: list[dict] = []
    valid_bytes = []
    repaired_bytes = 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise RuntimeError(f"Malformed non-trailing JSONL record in {path} at line {index + 1}")
            repaired_bytes = len(line)
            break
        parsed.append(row)
        valid_bytes.append(line)
    ids = [int(row["index"]) for row in parsed]
    if len(ids) != len(set(ids)) or any(sample_id not in valid_ids for sample_id in ids):
        raise RuntimeError(f"Partial cache IDs are duplicated or out of range: {path}")
    if model_path is not None and any(row.get("model") != model_path for row in parsed):
        raise RuntimeError(f"Partial cache uses a different model path: {path}")
    backup_path = None
    if repaired_bytes:
        backup_path = path.with_name(path.name + f".interrupted-{datetime.now().strftime('%Y%m%d-%H%M%S')}.bak")
        if backup_path.exists():
            raise FileExistsError(backup_path)
        shutil.copy2(path, backup_path)
        temp = path.with_name(path.name + ".repair.tmp")
        temp.write_bytes(b"".join(valid_bytes))
        os.replace(temp, path)
    return {"path": str(path), "rows": len(parsed), "repaired": bool(repaired_bytes),
            "discarded_bytes": repaired_bytes, "backup": str(backup_path) if backup_path else None}


def validate_dataset_caches(output_dir: Path, model_id: str, dataset: str, model_path: str) -> dict:
    evidence = {}
    for folder in ("predictions", "reviews"):
        for filename, count in EXPECTED_FILES[dataset].items():
            path = output_dir / folder / model_id / filename
            rows = read_jsonl(path)
            validate_rows(rows, count, model_path if folder == "predictions" else None)
            evidence[f"{folder}/{filename}"] = {"count": len(rows), "path": str(path)}
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(EXPECTED_FILES), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--main-pid", type=int, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--minimum-free-mib", type=int, default=70000)
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    runner = repo_root / "code" / "public_baselines" / "run_evalscope_qwen35.py"
    merger = repo_root / "code" / "public_baselines" / "merge_evalscope_qwen35_dataset_cache.py"
    output_dir = args.output_dir.resolve()
    main_dir = args.main_output_dir.resolve(strict=True)
    receipt_path = args.receipt.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite chain receipt: {receipt_path}")
    if output_dir.exists() and not args.resume_existing:
        raise FileExistsError(f"Output exists; pass --resume-existing only for a verified interrupted run: {output_dir}")
    if not output_dir.exists() and args.resume_existing:
        raise FileNotFoundError(f"Cannot resume missing output: {output_dir}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name exactly the requested physical GPU")

    main_config = json.loads((main_dir / "evalscope_config.json").read_text(encoding="utf-8"))
    model_path = args.model.resolve(strict=True)
    if normalized_model_path(main_config) != model_path or main_config.get("model_id") != args.model_id:
        raise RuntimeError("Requested model does not match the active full-suite configuration")
    if args.dataset not in main_config.get("datasets", []):
        raise RuntimeError(f"{args.dataset} is not part of the active full-suite dataset list")
    if main_config.get("generation_config") != EXPECTED_GENERATION:
        raise RuntimeError("The active full-suite generation protocol differs")
    main_stage = validate_main_stage(args.main_pid, args.main_log.resolve(strict=True), args.dataset)
    version = importlib.metadata.version("evalscope")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}, got {version}")
    free = int(subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0])
    if free < args.minimum_free_mib:
        raise RuntimeError(f"GPU {args.gpu} has {free} MiB free; need {args.minimum_free_mib} MiB")

    source_config_path = output_dir / "evalscope_config.json"
    if args.resume_existing:
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
        validate_configs(source_config, main_config, args.dataset)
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
        "dataset": args.dataset,
        "expected_sample_count": sum(EXPECTED_FILES[args.dataset].values()),
        "output_dir": str(output_dir),
        "main_output_dir": str(main_dir),
        "main_pid": args.main_pid,
        "main_stage_at_start": main_stage,
        "generation_config": EXPECTED_GENERATION,
        "seed": 42,
        "eval_batch_size": 1,
        "evalscope_version": version,
        "math_qa_included": False,
        "resume_existing": args.resume_existing,
        "worker_stdout": str(stdout_path),
    }
    write_receipt(receipt_path, receipt)

    command = [
        sys.executable, "-u", str(runner),
        "--model", str(model_path),
        "--model-id", args.model_id,
        "--output-dir", str(output_dir),
        "--datasets", args.dataset,
        "--max-tokens", str(EXPECTED_GENERATION["max_tokens"]),
        "--eval-batch-size", "1",
        "--dataset-hub", "huggingface",
    ]

    try:
        if args.resume_existing:
            repairs = []
            for folder in ("predictions", "reviews"):
                base = output_dir / folder / args.model_id
                if base.exists():
                    for filename, count in EXPECTED_FILES[args.dataset].items():
                        repairs.append(repair_trailing_jsonl(
                            base / filename, range(count), str(model_path) if folder == "predictions" else None
                        ))
            receipt["partial_cache_repair"] = repairs
            with stdout_path.open("w", encoding="utf-8") as stdout:
                from evalscope import TaskConfig, run_task

                task = TaskConfig(
                    model=source_config["model"],
                    model_id=source_config["model_id"],
                    model_args=source_config["model_args"],
                    eval_type=source_config["eval_type"],
                    datasets=[args.dataset],
                    dataset_args=source_config.get("dataset_args", {}),
                    dataset_hub=source_config["dataset_hub"],
                    generation_config=source_config["generation_config"],
                    eval_batch_size=source_config["eval_batch_size"],
                    limit=source_config["limit"],
                    seed=source_config["seed"],
                    use_sandbox=source_config.get("use_sandbox", False),
                    no_timestamp=True,
                    work_dir=str(output_dir),
                    use_cache=str(output_dir),
                    evalscope_version=EXPECTED_VERSION,
                )
                result = run_task(task)
            receipt["resume_result"] = str(result)
        else:
            env = os.environ.copy()
            env["PYTHONPATH"] = child_pythonpath(repo_root, env.get("PYTHONPATH"))
            with stdout_path.open("w", encoding="utf-8") as stdout:
                worker = subprocess.run(command, cwd=repo_root, env=env, stdout=stdout, stderr=subprocess.STDOUT, check=False)
            receipt["worker_exit_code"] = worker.returncode
            if worker.returncode != 0:
                receipt.update({"status": "worker_failed", "ended_at": now()})
                write_receipt(receipt_path, receipt)
                return worker.returncode or 1
            source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
            validate_configs(source_config, main_config, args.dataset)

        receipt["cache_evidence"] = validate_dataset_caches(output_dir, args.model_id, args.dataset, str(model_path))
        report_path = output_dir / "reports" / args.model_id / f"{args.dataset}.json"
        if not report_path.is_file():
            raise RuntimeError(f"Missing EvalScope dataset report: {report_path}")
        merge_receipt = receipt_path.with_name("merge_receipt.json")
        merge_command = [
            sys.executable, str(merger),
            "--dataset", args.dataset,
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
            "dataset_report": str(report_path),
        })
        write_receipt(receipt_path, receipt)
        return 0 if merged.returncode == 0 else 2
    except BaseException as exc:
        receipt.update({"status": "failed", "ended_at": now(),
                        "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        write_receipt(receipt_path, receipt)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
