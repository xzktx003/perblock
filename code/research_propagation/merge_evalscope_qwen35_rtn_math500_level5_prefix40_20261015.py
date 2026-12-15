#!/usr/bin/env python3
"""Safely merge a completed RTN Level 5 prefix cache before the main run enters Level 5."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import time


MODEL_ID = "qwen35_rtn_retry1"
SHARD_COUNT = 40


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_atomic(path: Path, source: Path) -> None:
    temp = path.with_name(path.name + ".prefix40.tmp")
    temp.write_bytes(source.read_bytes())
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-receipt", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--merge-receipt", type=Path, required=True)
    args = parser.parse_args()

    shard_path = args.shard_receipt.resolve(strict=True)
    main_path = args.main_receipt.resolve(strict=True)
    log_path = args.main_log.resolve(strict=True)
    main_output = args.main_output_dir.resolve(strict=True)
    merge_path = args.merge_receipt.resolve()
    if merge_path.exists():
        raise FileExistsError(f"Merge already recorded: {merge_path}")

    shard = json.loads(shard_path.read_text(encoding="utf-8"))
    main = json.loads(main_path.read_text(encoding="utf-8"))
    if shard.get("status") != "complete" or shard.get("shard_count") != SHARD_COUNT:
        raise RuntimeError("Shard receipt is not complete for exactly 60 samples")
    if main.get("status") != "running" or not main.get("pid"):
        raise RuntimeError("Main RTN evaluation is not actively running")
    try:
        os.kill(int(main["pid"]), 0)
    except OSError as exc:
        raise RuntimeError("Main RTN process is no longer live") from exc

    log_age = time.time() - log_path.stat().st_mtime
    if log_age > 300:
        raise RuntimeError(f"Main EvalScope log is stale ({log_age:.0f}s); refusing cache merge")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    level4_pos = log_text.rfind("Predicting[math_500@Level 4]")
    level5_pos = log_text.rfind("Predicting[math_500@Level 5]")
    if level4_pos < 0 or level5_pos > level4_pos:
        raise RuntimeError("Main evaluator is no longer demonstrably on MATH-500 Level 4")
    current_level4 = log_text[level4_pos:]
    remaining = re.findall(r"Remaining:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", current_level4)
    if not remaining:
        raise RuntimeError("Cannot read a fresh Level 4 remaining-time estimate")
    h, m, s = remaining[-1]
    level4_remaining_seconds = int(h) * 3600 + int(m) * 60 + float(s)
    if level4_remaining_seconds < 15 * 60:
        raise RuntimeError("Level 4 is too close to completion; refusing a race with the Level 5 cache reader")

    canonical_pred = main_output / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    canonical_review = main_output / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    if canonical_pred.exists() or canonical_review.exists():
        raise FileExistsError("Canonical Level 5 cache exists; main evaluator may already be entering this subset")

    shard_cache = Path(shard["isolated_cache_dir"])
    source_pred = shard_cache / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    source_review = shard_cache / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    predictions, reviews = read_jsonl(source_pred), read_jsonl(source_review)
    expected = list(range(SHARD_COUNT))
    pred_ids = [int(row["index"]) for row in predictions]
    review_ids = [int(row["index"]) for row in reviews]
    if len(predictions) != SHARD_COUNT or sorted(pred_ids) != expected or len(set(pred_ids)) != SHARD_COUNT:
        raise RuntimeError("Shard prediction cache does not contain exact canonical IDs 0..39")
    if len(reviews) != SHARD_COUNT or sorted(review_ids) != expected or len(set(review_ids)) != SHARD_COUNT:
        raise RuntimeError("Shard review cache does not contain exact canonical IDs 0..39")
    if set(pred_ids) != set(review_ids):
        raise RuntimeError("Shard prediction/review IDs do not match")
    expected_model_path = str(Path(shard["model_path"]).resolve())
    if any(row.get("model") != expected_model_path for row in predictions):
        raise RuntimeError("Shard prediction cache model identity differs from the RTN checkpoint")

    lock_path = merge_path.with_suffix(merge_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Recheck the timing gate immediately before touching the canonical cache.
        if time.time() - log_path.stat().st_mtime > 300:
            raise RuntimeError("Main EvalScope log became stale before merge")
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        level4_pos = log_text.rfind("Predicting[math_500@Level 4]")
        level5_pos = log_text.rfind("Predicting[math_500@Level 5]")
        if level4_pos < 0 or level5_pos > level4_pos:
            raise RuntimeError("Main evaluator changed subsets immediately before merge")
        if canonical_pred.exists() or canonical_review.exists():
            raise FileExistsError("Canonical Level 5 cache appeared before merge")
        canonical_pred.parent.mkdir(parents=True, exist_ok=True)
        canonical_review.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(canonical_pred, source_pred)
        write_atomic(canonical_review, source_review)

    # Verify the canonical files after atomic replacement.
    merged_pred, merged_review = read_jsonl(canonical_pred), read_jsonl(canonical_review)
    if [int(row["index"]) for row in merged_pred] != pred_ids or [int(row["index"]) for row in merged_review] != review_ids:
        raise RuntimeError("Canonical files differ from the validated isolated shard")
    result = {
        "status": "merged_prefix40",
        "merged_at": now(),
        "main_process_pid": main["pid"],
        "main_evalscope_stage": "MATH-500 Level 4",
        "level4_remaining_seconds_at_merge": level4_remaining_seconds,
        "canonical_prediction_cache": str(canonical_pred),
        "canonical_prediction_sha256": sha256(canonical_pred),
        "canonical_prediction_count": len(merged_pred),
        "canonical_review_cache": str(canonical_review),
        "canonical_review_sha256": sha256(canonical_review),
        "canonical_review_count": len(merged_review),
        "sample_indices": expected,
        "partial_metric_published": False,
        "final_metric_source": "complete main RTN EvalScope suite only",
    }
    merge_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shard["cache_merge"] = result
    shard_path.write_text(json.dumps(shard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
