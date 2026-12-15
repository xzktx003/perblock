#!/usr/bin/env python3
"""Guardedly merge complete even/odd RTN GPQA cache shards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


MODEL_ID = "qwen35_rtn_retry1"
COUNT = 198


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def cache_file(root: Path, folder: str) -> Path:
    matches = sorted((root / folder / MODEL_ID).glob("gpqa_diamond_*.jsonl"))
    if len(matches) > 1:
        raise RuntimeError(f"Expected one {folder} cache file in {root}: {matches}")
    return matches[0] if matches else root / folder / MODEL_ID / "gpqa_diamond_default.jsonl"


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def process_is_running(pid: int) -> bool:
    """Treat a terminated process that has not yet been reaped as stopped."""
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            # The comm field may contain spaces and parentheses; state follows its last ')'.
            state = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].strip().split()[0]
            if state in {"Z", "X"}:
                return False
        except (IndexError, OSError):
            pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--even-receipt", type=Path, required=True)
    parser.add_argument("--odd-receipt", type=Path, required=True)
    parser.add_argument("--even-cache", type=Path, required=True)
    parser.add_argument("--odd-cache", type=Path, required=True)
    parser.add_argument("--old-worker-receipt", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--merge-receipt", type=Path, required=True)
    parser.add_argument("--max-log-age-seconds", type=int, default=300)
    args = parser.parse_args()

    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_id") != MODEL_ID or config.get("seed") != 42:
        raise RuntimeError("Canonical RTN config identity/seed changed")
    if args.merge_receipt.exists():
        raise FileExistsError(f"Refusing to overwrite merge receipt: {args.merge_receipt}")

    main_state = json.loads(args.main_receipt.read_text(encoding="utf-8"))
    pid = int(main_state["pid"])
    if not process_is_running(pid):
        raise RuntimeError(f"Main RTN process {pid} is not active")
    if main_state.get("status") != "running":
        raise RuntimeError(f"Main RTN run is not active: {main_state.get('status')}")
    if not args.main_log.is_file():
        raise RuntimeError(f"Missing main RTN progress log: {args.main_log}")
    age = __import__("time").time() - args.main_log.stat().st_mtime
    if age > args.max_log_age_seconds:
        raise RuntimeError(f"Main RTN log is stale ({age:.0f}s)")
    log_text = args.main_log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    lines = [line for line in log_text.splitlines() if "Predicting[" in line]
    if not lines:
        raise RuntimeError("Could not determine the current main RTN stage")
    latest = lines[-1]
    if "Predicting[math_500@Level 4]" not in latest and "Predicting[math_500@Level 5]" not in latest:
        raise RuntimeError(f"Main RTN is no longer in MATH-500 before GPQA: {latest[-300:]}")

    old_state = json.loads(args.old_worker_receipt.read_text(encoding="utf-8"))
    old_pid = int(old_state["pid"])
    if process_is_running(old_pid):
        raise RuntimeError(f"Old shared-cache GPQA worker {old_pid} is still alive")
    if old_state.get("status") != "superseded_partial":
        raise RuntimeError(f"Old GPQA worker receipt is not marked superseded_partial: {old_state.get('status')}")

    model_path = str(Path(config["model_args"]["model_path"]).resolve(strict=True))
    shard_data = []
    for parity, receipt_path, cache_dir in (
        (0, args.even_receipt, args.even_cache),
        (1, args.odd_receipt, args.odd_cache),
    ):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "complete" or int(receipt.get("parity", -1)) != parity:
            raise RuntimeError(f"Shard {parity} is not complete: {receipt.get('status')}")
        if receipt.get("model_path") != model_path or receipt.get("seed") != 42:
            raise RuntimeError(f"Shard {parity} model path or seed differs")
        preds = read_jsonl(cache_file(cache_dir, "predictions"))
        reviews = read_jsonl(cache_file(cache_dir, "reviews"))
        expected = set(range(parity, COUNT, 2))
        if {int(x["index"]) for x in preds} != expected or len(preds) != len(expected):
            raise RuntimeError(f"Shard {parity} predictions do not cover its exact sample ids")
        if {int(x["index"]) for x in reviews} != expected or len(reviews) != len(expected):
            raise RuntimeError(f"Shard {parity} reviews do not cover its exact sample ids")
        if any(x.get("model") != model_path for x in preds):
            raise RuntimeError(f"Shard {parity} prediction model path differs")
        shard_data.append((preds, reviews))

    predictions = sorted(shard_data[0][0] + shard_data[1][0], key=lambda x: int(x["index"]))
    reviews = sorted(shard_data[0][1] + shard_data[1][1], key=lambda x: int(x["index"]))
    expected_all = list(range(COUNT))
    if [int(x["index"]) for x in predictions] != expected_all:
        raise RuntimeError("Combined prediction cache is not exactly ids 0..197")
    if [int(x["index"]) for x in reviews] != expected_all:
        raise RuntimeError("Combined review cache is not exactly ids 0..197")

    canonical = config_path.parent
    canonical_pred = cache_file(canonical, "predictions")
    canonical_review = cache_file(canonical, "reviews")
    canonical_report = canonical / "reports" / MODEL_ID / "gpqa_diamond.json"
    if args.backup_dir.exists():
        raise FileExistsError(f"Backup already exists: {args.backup_dir}")
    args.backup_dir.mkdir(parents=True)
    for path in (canonical_pred, canonical_review, canonical_report):
        if path.exists():
            target = args.backup_dir / path.relative_to(canonical)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)

    try:
        atomic_jsonl(canonical_pred, predictions)
        atomic_jsonl(canonical_review, reviews)
        # The main full-suite EvalScope invocation rebuilds the aggregate GPQA report.
        if canonical_report.exists():
            raise RuntimeError("Partial GPQA report unexpectedly remains after backup")
        receipt = {
            "status": "complete",
            "merged_at": now(),
            "main_pid": pid,
            "main_stage_evidence": latest[-500:],
            "main_log_age_seconds": round(age, 1),
            "archived_old_partial_worker_receipt": str(args.old_worker_receipt),
            "backup_dir": str(args.backup_dir),
            "prediction_cache": str(canonical_pred),
            "prediction_count": len(predictions),
            "prediction_sha256": sha256(canonical_pred),
            "review_cache": str(canonical_review),
            "review_count": len(reviews),
            "review_sha256": sha256(canonical_review),
            "sample_indices": expected_all,
            "shards": [json.loads(p.read_text(encoding="utf-8")) for p in (args.even_receipt, args.odd_receipt)],
            "final_metric_publication": "deferred to the complete canonical RTN full-suite evaluation",
        }
        args.merge_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.merge_receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt["status"], "prediction_count": len(predictions), "review_count": len(reviews)}, ensure_ascii=False))
        return 0
    except BaseException:
        for path in (canonical_pred, canonical_review):
            path.unlink(missing_ok=True)
        for archived in args.backup_dir.rglob("*"):
            if archived.is_file():
                restored = canonical / archived.relative_to(args.backup_dir)
                restored.parent.mkdir(parents=True, exist_ok=True)
                os.replace(archived, restored)
        for directory in sorted((p for p in args.backup_dir.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            directory.rmdir()
        args.backup_dir.rmdir()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
