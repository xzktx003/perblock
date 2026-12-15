#!/usr/bin/env python3
"""Wait quietly for an isolated Level 5 ID range, then merge only if still safe."""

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


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefix30-receipt", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--deadline-hours", type=float, default=5.0)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    shard_receipt = root / "receipt.json"
    merge_receipt = root / "merge_receipt.json"
    monitor = root / "merge_watcher.json"
    deadline = time.monotonic() + args.deadline_hours * 3600
    merge_script = Path(__file__).with_name("merge_evalscope_qwen35_rtn_math500_level5_range_20261016.py")

    while True:
        try:
            shard = json.loads(shard_receipt.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            shard = None
        status = shard.get("status") if shard else "receipt_not_ready"
        if status == "failed":
            write_json(monitor, {"status": "shard_failed", "updated_at": now(), "error": shard.get("error")})
            return 1
        if status == "complete":
            command = [
                sys.executable, str(merge_script),
                "--range-receipt", str(shard_receipt),
                "--prefix30-receipt", str(args.prefix30_receipt.resolve(strict=True)),
                "--main-receipt", str(args.main_receipt.resolve(strict=True)),
                "--main-log", str(args.main_log.resolve(strict=True)),
                "--main-output-dir", str(args.main_output_dir.resolve(strict=True)),
                "--merge-receipt", str(merge_receipt),
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode == 0:
                write_json(monitor, {"status": "complete", "updated_at": now(),
                                     "merge_receipt": str(merge_receipt), "stdout": result.stdout.strip()})
                return 0
            text = ""
            log_path = args.main_log.resolve()
            if log_path.is_file():
                lines = [line for line in log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines() if "Predicting[" in line]
                text = lines[-1][-400:] if lines else ""
            if "Predicting[math_500@Level 5]" in text or "Predicting[gpqa_diamond" in text:
                write_json(monitor, {"status": "merge_too_late", "updated_at": now(),
                                     "error": text, "merger_stderr": result.stderr[-2000:]})
                return 2
            write_json(monitor, {"status": "merge_error", "updated_at": now(),
                                 "merger_stdout": result.stdout[-2000:], "merger_stderr": result.stderr[-2000:]})
            return 3
        if time.monotonic() >= deadline:
            write_json(monitor, {"status": "deadline_exceeded", "updated_at": now(),
                                 "error": "No safe merge completed before the configured Level 4 window ended."})
            return 4
        write_json(monitor, {"status": "waiting", "updated_at": now(), "shard_status": status})
        time.sleep(max(30, args.interval_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
