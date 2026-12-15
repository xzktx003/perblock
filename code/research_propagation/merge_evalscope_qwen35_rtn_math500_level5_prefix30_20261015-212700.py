#!/usr/bin/env python3
"""Safely merge a complete prefix30 cache while the main RTN run remains on Level 4."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time


MODEL_ID = "qwen35_rtn_retry1"
SHARD_COUNT = 30


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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
    output_dir = args.main_output_dir.resolve(strict=True)
    merge_path = args.merge_receipt.resolve()
    if merge_path.exists():
        raise FileExistsError(f"Merge already recorded: {merge_path}")
    shard = json.loads(shard_path.read_text(encoding="utf-8"))
    main = json.loads(main_path.read_text(encoding="utf-8"))
    if shard.get("status") != "complete" or int(shard.get("shard_count", -1)) != SHARD_COUNT:
        raise RuntimeError("Prefix shard is not complete for exactly 30 canonical samples")
    if main.get("status") != "running" or not main.get("pid"):
        raise RuntimeError("Main RTN evaluation is not active")
    try:
        os.kill(int(main["pid"]), 0)
    except OSError as exc:
        raise RuntimeError("Main RTN process is no longer live") from exc

    age = time.time() - log_path.stat().st_mtime
    if age > 300:
        raise RuntimeError(f"Main EvalScope progress log is stale ({age:.0f}s)")
    log_text = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    level4_pos = log_text.rfind("Predicting[math_500@Level 4]")
    level5_pos = log_text.rfind("Predicting[math_500@Level 5]")
    if level4_pos < 0 or level5_pos > level4_pos:
        raise RuntimeError("Main RTN is no longer demonstrably on MATH-500 Level 4")
    remaining = re.findall(r"Remaining:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", log_text[level4_pos:])
    if not remaining:
        raise RuntimeError("Could not read a fresh Level 4 remaining estimate")
    hours, minutes, seconds = remaining[-1]
    remaining_seconds = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if remaining_seconds < 15 * 60:
        raise RuntimeError("Level 4 is within 15 minutes of completion; refusing cache merge")

    canonical_pred = output_dir / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    canonical_review = output_dir / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    if canonical_pred.exists() or canonical_review.exists():
        raise FileExistsError("Canonical Level 5 cache exists; main run may have entered the subset")

    cache_dir = Path(shard["isolated_cache_dir"])
    source_pred = cache_dir / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    source_review = cache_dir / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    predictions, reviews = read_jsonl(source_pred), read_jsonl(source_review)
    expected = list(range(SHARD_COUNT))
    pred_ids = [int(row["index"]) for row in predictions]
    review_ids = [int(row["index"]) for row in reviews]
    if len(predictions) != SHARD_COUNT or sorted(pred_ids) != expected or len(set(pred_ids)) != SHARD_COUNT:
        raise RuntimeError("Prefix prediction cache does not contain exact canonical IDs 0..29")
    if len(reviews) != SHARD_COUNT or sorted(review_ids) != expected or len(set(review_ids)) != SHARD_COUNT:
        raise RuntimeError("Prefix review cache does not contain exact canonical IDs 0..29")
    if set(pred_ids) != set(review_ids):
        raise RuntimeError("Prefix prediction and review IDs differ")
    model_path = str(Path(shard["model_path"]).resolve())
    if any(row.get("model") != model_path for row in predictions):
        raise RuntimeError("Prefix checkpoint identity differs from the RTN model")

    lock_path = merge_path.with_suffix(merge_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if time.time() - log_path.stat().st_mtime > 300:
            raise RuntimeError("Main log became stale before merge")
        latest = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        p4 = latest.rfind("Predicting[math_500@Level 4]")
        p5 = latest.rfind("Predicting[math_500@Level 5]")
        if p4 < 0 or p5 > p4:
            raise RuntimeError("Main RTN changed subsets immediately before merge")
        if canonical_pred.exists() or canonical_review.exists():
            raise FileExistsError("Canonical Level 5 cache appeared before merge")
        canonical_pred.parent.mkdir(parents=True, exist_ok=True)
        canonical_review.parent.mkdir(parents=True, exist_ok=True)
        for source, target in ((source_pred, canonical_pred), (source_review, canonical_review)):
            temp = target.with_name(target.name + ".prefix30.tmp")
            temp.write_bytes(source.read_bytes())
            os.replace(temp, target)

    merged_pred, merged_review = read_jsonl(canonical_pred), read_jsonl(canonical_review)
    if [int(row["index"]) for row in merged_pred] != expected or [int(row["index"]) for row in merged_review] != expected:
        raise RuntimeError("Canonical cache readback did not match validated prefix rows")
    result = {
        "status": "merged_prefix30",
        "merged_at": now(),
        "main_process_pid": main["pid"],
        "main_evalscope_stage": "MATH-500 Level 4",
        "level4_remaining_seconds_at_merge": remaining_seconds,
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
