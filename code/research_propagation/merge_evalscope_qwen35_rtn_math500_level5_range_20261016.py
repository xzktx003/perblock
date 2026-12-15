#!/usr/bin/env python3
"""Append a validated Level 5 ID range to the main RTN cache before its reader advances."""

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
PREFIX_START = 0
PREFIX_END = 30


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_stage(log_path: Path) -> tuple[float, str]:
    age = time.time() - log_path.stat().st_mtime
    if age > 300:
        raise RuntimeError(f"Main EvalScope log is stale ({age:.0f}s)")
    text = log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    level4_pos = text.rfind("Predicting[math_500@Level 4]")
    level5_pos = text.rfind("Predicting[math_500@Level 5]")
    if level4_pos < 0 or level5_pos > level4_pos:
        raise RuntimeError("Main RTN is no longer demonstrably on MATH-500 Level 4")
    remaining = re.findall(r"Remaining:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text[level4_pos:])
    if not remaining:
        raise RuntimeError("Could not read a fresh Level 4 remaining estimate")
    hours, minutes, seconds = remaining[-1]
    seconds_left = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if seconds_left < 15 * 60:
        raise RuntimeError("Level 4 is within 15 minutes of completion; refusing a cache race")
    return seconds_left, "MATH-500 Level 4"


def write_atomic(path: Path, rows: list[dict]) -> None:
    temp = path.with_name(path.name + ".range.tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range-receipt", type=Path, required=True)
    parser.add_argument("--prefix30-receipt", type=Path, required=True)
    parser.add_argument("--main-receipt", type=Path, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--merge-receipt", type=Path, required=True)
    args = parser.parse_args()

    range_path = args.range_receipt.resolve(strict=True)
    prefix_path = args.prefix30_receipt.resolve(strict=True)
    main_path = args.main_receipt.resolve(strict=True)
    log_path = args.main_log.resolve(strict=True)
    output_dir = args.main_output_dir.resolve(strict=True)
    merge_path = args.merge_receipt.resolve()
    if merge_path.exists():
        raise FileExistsError(f"Merge already recorded: {merge_path}")

    shard = json.loads(range_path.read_text(encoding="utf-8"))
    prefix = json.loads(prefix_path.read_text(encoding="utf-8"))
    main_receipt = json.loads(main_path.read_text(encoding="utf-8"))
    if shard.get("status") != "complete" or shard.get("seed") != 42:
        raise RuntimeError("Range shard is not complete under the fixed seed42 protocol")
    start = int(shard.get("shard_start_id", -1))
    end = int(shard.get("shard_end_id_exclusive", -1))
    expected_range = list(range(start, end))
    if start != PREFIX_END or not expected_range or shard.get("sample_indices") != expected_range:
        raise RuntimeError("Range shard must immediately follow canonical prefix IDs 0..29")
    if int(shard.get("shard_count", -1)) != len(expected_range):
        raise RuntimeError("Range receipt count disagrees with its ID interval")
    if prefix.get("status") != "complete" or int(prefix.get("shard_count", -1)) != PREFIX_END:
        raise RuntimeError("The canonical 0..29 prefix receipt is not complete")
    if main_receipt.get("status") != "running" or not main_receipt.get("pid"):
        raise RuntimeError("Main RTN evaluation is not active")
    try:
        os.kill(int(main_receipt["pid"]), 0)
    except OSError as exc:
        raise RuntimeError("Main RTN process is no longer live") from exc
    remaining_seconds, stage = safe_stage(log_path)

    canonical_pred = output_dir / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    canonical_review = output_dir / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    prefix_cache = Path(prefix["isolated_cache_dir"])
    prefix_pred = prefix_cache / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    prefix_review = prefix_cache / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    if not canonical_pred.is_file() or not canonical_review.is_file():
        raise RuntimeError("The canonical cache does not contain the verified 0..29 prefix")
    if prefix.get("cache_evidence", {}).get("sample_indices") != list(range(PREFIX_END)):
        raise RuntimeError("Prefix receipt does not prove exact canonical IDs 0..29")
    if canonical_pred.read_bytes() != prefix_pred.read_bytes() or canonical_review.read_bytes() != prefix_review.read_bytes():
        raise RuntimeError("The pre-existing canonical cache differs from the isolated, hash-verified prefix")

    source_cache = Path(shard["isolated_cache_dir"])
    source_pred = source_cache / "predictions" / MODEL_ID / "math_500_Level 5.jsonl"
    source_review = source_cache / "reviews" / MODEL_ID / "math_500_Level 5.jsonl"
    source_predictions, source_reviews = read_jsonl(source_pred), read_jsonl(source_review)
    source_pids = [int(row["index"]) for row in source_predictions]
    source_rids = [int(row["index"]) for row in source_reviews]
    if sorted(source_pids) != expected_range or len(set(source_pids)) != len(expected_range):
        raise RuntimeError("Range prediction cache IDs/count do not match the declared interval")
    if sorted(source_rids) != expected_range or len(set(source_rids)) != len(expected_range):
        raise RuntimeError("Range review cache IDs/count do not match the declared interval")
    if set(source_pids) != set(source_rids):
        raise RuntimeError("Range prediction and review IDs differ")
    model_path = str(Path(shard["model_path"]).resolve())
    if str(Path(prefix["model_path"]).resolve()) != model_path:
        raise RuntimeError("Prefix and range shards use different model checkpoint paths")
    if any(row.get("model") != model_path for row in source_predictions):
        raise RuntimeError("Range predictions use another checkpoint path")

    lock_path = merge_path.with_suffix(merge_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remaining_seconds, stage = safe_stage(log_path)
        if canonical_pred.read_bytes() != prefix_pred.read_bytes() or canonical_review.read_bytes() != prefix_review.read_bytes():
            raise RuntimeError("Canonical prefix changed before atomic merge")
        prefix_predictions = read_jsonl(canonical_pred)
        prefix_reviews = read_jsonl(canonical_review)
        prefix_pids = [int(row["index"]) for row in prefix_predictions]
        prefix_rids = [int(row["index"]) for row in prefix_reviews]
        if sorted(prefix_pids) != list(range(PREFIX_END)) or len(set(prefix_pids)) != PREFIX_END:
            raise RuntimeError("Canonical predictions are not exactly IDs 0..29")
        if sorted(prefix_rids) != list(range(PREFIX_END)) or len(set(prefix_rids)) != PREFIX_END:
            raise RuntimeError("Canonical reviews are not exactly IDs 0..29")
        merged_predictions = sorted(prefix_predictions + source_predictions, key=lambda row: int(row["index"]))
        merged_reviews = sorted(prefix_reviews + source_reviews, key=lambda row: int(row["index"]))
        full_ids = list(range(end))
        if [int(row["index"]) for row in merged_predictions] != full_ids:
            raise RuntimeError("Merged prediction IDs are not a unique canonical prefix")
        if [int(row["index"]) for row in merged_reviews] != full_ids:
            raise RuntimeError("Merged review IDs are not a unique canonical prefix")
        write_atomic(canonical_pred, merged_predictions)
        write_atomic(canonical_review, merged_reviews)

    if [int(row["index"]) for row in read_jsonl(canonical_pred)] != list(range(end)):
        raise RuntimeError("Prediction cache failed post-merge readback")
    if [int(row["index"]) for row in read_jsonl(canonical_review)] != list(range(end)):
        raise RuntimeError("Review cache failed post-merge readback")
    result = {
        "status": "merged_prefix30_plus_range",
        "merged_at": now(),
        "main_process_pid": main_receipt["pid"],
        "main_evalscope_stage": stage,
        "level4_remaining_seconds_at_merge": remaining_seconds,
        "prefix_ids": list(range(PREFIX_END)),
        "range_ids": expected_range,
        "sample_indices": list(range(end)),
        "canonical_prediction_cache": str(canonical_pred),
        "canonical_prediction_sha256": sha256(canonical_pred),
        "canonical_prediction_count": end,
        "canonical_review_cache": str(canonical_review),
        "canonical_review_sha256": sha256(canonical_review),
        "canonical_review_count": end,
        "prefix_source_sha256": {"prediction": sha256(prefix_pred), "review": sha256(prefix_review)},
        "range_source_sha256": {"prediction": sha256(source_pred), "review": sha256(source_review)},
        "partial_metric_published": False,
        "final_metric_source": "complete main RTN EvalScope suite only",
    }
    merge_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shard["cache_merge"] = result
    range_path.write_text(json.dumps(shard, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
