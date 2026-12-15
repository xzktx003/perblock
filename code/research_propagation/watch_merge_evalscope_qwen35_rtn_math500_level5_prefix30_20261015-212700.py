#!/usr/bin/env python3
"""Quietly merge a completed Level 5 prefix while the main run is still on Level 4."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--deadline-hours", type=float, default=9)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    shard_receipt = root / "receipt.json"
    merge_receipt = root / "merge_receipt.json"
    monitor = root / "merge_watcher.json"
    queue_path = root / "queue.json"
    merge_script = Path(__file__).with_name("merge_evalscope_qwen35_rtn_math500_level5_prefix30_20261015-212700.py")
    output_dir = args.config.resolve(strict=True).parent
    deadline = time.monotonic() + args.deadline_hours * 3600

    while True:
        shard = read_json(shard_receipt)
        status = shard.get("status") if shard else "receipt_not_ready"
        if status == "failed":
            error = shard.get("error", "unknown shard error")
            write_json(monitor, {"status": "shard_failed", "updated_at": now(), "error": error})
            queue = read_json(queue_path) or {}
            queue.update({"status": "shard_failed", "merge": {**queue.get("merge", {}), "status": "blocked", "error": error}})
            write_json(queue_path, queue)
            return 1

        if status == "complete":
            command = [
                sys.executable, str(merge_script),
                "--shard-receipt", str(shard_receipt),
                "--main-receipt", str(args.main_receipt),
                "--main-log", str(args.main_log),
                "--main-output-dir", str(output_dir),
                "--merge-receipt", str(merge_receipt),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                queue = read_json(queue_path) or {}
                queue.update({"status": "merged_waiting_main_suite", "merge": {**queue.get("merge", {}), "status": "complete", "receipt": str(merge_receipt), "merged_at": now()}})
                write_json(queue_path, queue)
                write_json(monitor, {"status": "complete", "updated_at": now(), "merge_receipt": str(merge_receipt), "stdout": result.stdout.strip()})
                return 0
            text = ""
            if args.main_log.is_file():
                lines = [line for line in args.main_log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines() if "Predicting[" in line]
                text = lines[-1][-400:] if lines else ""
            if "Predicting[math_500@Level 5]" in text or "Predicting[gpqa_diamond" in text:
                error = "Main RTN advanced beyond Level 4 before prefix merge: " + text
                write_json(monitor, {"status": "merge_too_late", "updated_at": now(), "error": error, "merger_stderr": result.stderr[-2000:]})
                queue = read_json(queue_path) or {}
                queue.update({"status": "merge_too_late", "merge": {**queue.get("merge", {}), "status": "blocked", "error": error}})
                write_json(queue_path, queue)
                return 2

        if time.monotonic() >= deadline:
            error = f"No safe Level 4 merge by {args.deadline_hours:g} hour deadline."
            write_json(monitor, {"status": "deadline_exceeded", "updated_at": now(), "error": error})
            queue = read_json(queue_path) or {}
            queue.update({"status": "merge_deadline_exceeded", "merge": {**queue.get("merge", {}), "status": "blocked", "error": error}})
            write_json(queue_path, queue)
            return 3
        write_json(monitor, {"status": "waiting", "updated_at": now(), "shard_status": status})
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
