#!/usr/bin/env python3
"""Quietly wait for both RTN GPQA shards, then run the guarded cache merge."""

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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_state(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--old-worker-receipt", type=Path, required=True)
    parser.add_argument("--interval-seconds", type=int, default=300)
    parser.add_argument("--deadline-hours", type=float, default=24)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    even_receipt = root / "receipt_even.json"
    odd_receipt = root / "receipt_odd.json"
    even_cache = root / "cache_even"
    odd_cache = root / "cache_odd"
    merge_receipt = root / "merge_receipt.json"
    backup_dir = root / "pre_shard_archive" / f"canonical_gpqa_before_merge_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    monitor_path = root / "merge_watcher.json"
    queue_path = root / "queue.json"
    merger = Path(__file__).with_name("merge_evalscope_qwen35_rtn_gpqa_shards_20261015-211700.py")
    deadline = time.monotonic() + args.deadline_hours * 3600

    while True:
        even = read_state(even_receipt)
        odd = read_state(odd_receipt)
        states = {"even": even.get("status") if even else "receipt_not_ready",
                  "odd": odd.get("status") if odd else "receipt_not_ready"}
        write_json(monitor_path, {"status": "waiting", "updated_at": now(), "workers": states})

        failed = [name for name, state in states.items() if state == "failed"]
        if failed:
            message = f"GPQA shard failure: {failed}"
            monitor = {"status": "failed", "updated_at": now(), "workers": states, "error": message}
            write_json(monitor_path, monitor)
            queue = read_state(queue_path) or {}
            queue.update({"status": "shard_failed", "merge": {**queue.get("merge", {}), "status": "blocked", "error": message}})
            write_json(queue_path, queue)
            return 1

        if even and odd and even.get("status") == "complete" and odd.get("status") == "complete":
            cmd = [
                sys.executable, str(merger),
                "--config", str(args.config),
                "--main-receipt", str(args.main_receipt),
                "--main-log", str(args.main_log),
                "--even-receipt", str(even_receipt),
                "--odd-receipt", str(odd_receipt),
                "--even-cache", str(even_cache),
                "--odd-cache", str(odd_cache),
                "--old-worker-receipt", str(args.old_worker_receipt),
                "--backup-dir", str(backup_dir),
                "--merge-receipt", str(merge_receipt),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                queue = read_state(queue_path) or {}
                queue.update({
                    "status": "merged_waiting_main_suite",
                    "merge": {**queue.get("merge", {}), "status": "complete", "merged_at": now(), "receipt": str(merge_receipt)},
                })
                write_json(queue_path, queue)
                write_json(monitor_path, {
                    "status": "complete",
                    "updated_at": now(),
                    "workers": states,
                    "merge_stdout": result.stdout.strip(),
                    "merge_receipt": str(merge_receipt),
                })
                return 0

            log_tail = ""
            if args.main_log.is_file():
                lines = args.main_log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines()
                relevant = [line for line in lines if "Predicting[" in line]
                log_tail = relevant[-1][-400:] if relevant else ""
            if "Predicting[gpqa_diamond" in log_tail:
                message = "Main RTN reached GPQA before the guarded merge could run: " + log_tail
                write_json(monitor_path, {"status": "late_merge_blocked", "updated_at": now(), "workers": states, "error": message, "merger_stderr": result.stderr[-2000:]})
                queue = read_state(queue_path) or {}
                queue.update({"status": "late_merge_blocked", "merge": {**queue.get("merge", {}), "status": "blocked", "error": message}})
                write_json(queue_path, queue)
                return 2

        if time.monotonic() >= deadline:
            message = f"No safe merge by {args.deadline_hours:g} hour deadline; main RTN stage may have advanced."
            write_json(monitor_path, {"status": "deadline_exceeded", "updated_at": now(), "workers": states, "error": message})
            queue = read_state(queue_path) or {}
            queue.update({"status": "merge_deadline_exceeded", "merge": {**queue.get("merge", {}), "status": "blocked", "error": message}})
            write_json(queue_path, queue)
            return 3

        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
