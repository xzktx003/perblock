#!/usr/bin/env python3
"""Safely publish a complete, isolated GPQA-Diamond cache into a live suite."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


DATASET = "gpqa_diamond"
EXPECTED_VERSION = "1.4.1"
EXPECTED_COUNT = 198
EXPECTED_GENERATION = {"max_tokens": 2048, "do_sample": False}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_file(root: Path, folder: str, model_id: str) -> Path:
    model_dir = root / folder / model_id
    matches = sorted(model_dir.glob(f"{DATASET}_*.jsonl"))
    if len(matches) > 1:
        raise RuntimeError(f"Expected one {DATASET} {folder} cache in {model_dir}, found {matches}")
    return matches[0] if matches else model_dir / f"{DATASET}_default.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_rows(rows: list[dict], model_path: str | None = None) -> None:
    ids = [int(row["index"]) for row in rows]
    if len(ids) != EXPECTED_COUNT or sorted(ids) != list(range(EXPECTED_COUNT)) or len(set(ids)) != EXPECTED_COUNT:
        raise RuntimeError(f"Expected exact {DATASET} IDs 0..{EXPECTED_COUNT - 1}; got {len(ids)} rows")
    if model_path is not None and any(row.get("model") != model_path for row in rows):
        raise RuntimeError("Prediction cache contains a different checkpoint path")


def normalized_model_path(config: dict) -> Path:
    return Path(config["model_args"]["model_path"]).resolve(strict=True)


def validate_configs(source: dict, main: dict) -> tuple[str, str]:
    if source.get("datasets") != [DATASET] or DATASET not in main.get("datasets", []):
        raise RuntimeError("Source must contain only GPQA-Diamond and the main suite must include it")
    if source.get("model_id") != main.get("model_id"):
        raise RuntimeError("Source and main model IDs differ")
    if normalized_model_path(source) != normalized_model_path(main):
        raise RuntimeError("Source and main checkpoint paths differ")
    if Path(source["model"]).resolve(strict=True) != Path(main["model"]).resolve(strict=True):
        raise RuntimeError("Source and main model fields resolve to different checkpoints")
    for config in (source, main):
        if config.get("evalscope_version") != EXPECTED_VERSION:
            raise RuntimeError(f"Expected EvalScope {EXPECTED_VERSION}")
        if config.get("seed") != 42 or config.get("limit") is not None or config.get("eval_batch_size") != 1:
            raise RuntimeError("Seed, full-split, or batch protocol differs")
        if config.get("generation_config") != EXPECTED_GENERATION:
            raise RuntimeError("Expected deterministic generation with max_tokens=2048")
        if config.get("dataset_hub") != "huggingface":
            raise RuntimeError("Expected the Hugging Face dataset source")
        if config.get("model_args", {}).get("precision") != "bfloat16":
            raise RuntimeError("Model loading precision differs")
        if config.get("model_args", {}).get("enable_thinking") is not False:
            raise RuntimeError("Thinking-mode setting differs")
    if source.get("dataset_hub") != main.get("dataset_hub"):
        raise RuntimeError("Dataset sources differ")
    for key in ("precision", "device_map", "attn_implementation", "enable_thinking"):
        if source.get("model_args", {}).get(key) != main.get("model_args", {}).get(key):
            raise RuntimeError(f"Model argument {key!r} differs")
    if source.get("dataset_args", {}).get(DATASET) != main.get("dataset_args", {}).get(DATASET):
        raise RuntimeError("GPQA dataset arguments differ")
    return str(normalized_model_path(main)), str(main["model_id"])


def combine_rows(existing: list[dict], source: list[dict], model_path: str | None = None) -> list[dict]:
    """Combine non-overlapping rows and require full canonical sample coverage."""
    current_ids = [int(row["index"]) for row in existing]
    source_ids = [int(row["index"]) for row in source]
    if len(current_ids) != len(set(current_ids)) or len(source_ids) != len(set(source_ids)):
        raise RuntimeError("Duplicate sample IDs in a GPQA cache")
    if set(current_ids) & set(source_ids):
        raise RuntimeError("Refusing to overwrite already cached GPQA sample IDs")
    if model_path is not None and any(row.get("model") != model_path for row in source):
        raise RuntimeError("Source predictions contain a different checkpoint path")
    merged = sorted(existing + source, key=lambda row: int(row["index"]))
    ids = [int(row["index"]) for row in merged]
    if ids != list(range(EXPECTED_COUNT)):
        raise RuntimeError(f"Merged GPQA cache is incomplete: {len(ids)}/{EXPECTED_COUNT} unique IDs")
    return merged


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def process_is_running(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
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


def validate_main_stage(pid: int, log_path: Path) -> str:
    if not process_is_running(pid):
        raise RuntimeError(f"Main EvalScope process {pid} is not live")
    age = time.time() - log_path.stat().st_mtime
    if age > 600:
        raise RuntimeError(f"Main EvalScope log is stale ({age:.0f}s)")
    lines = [
        line for line in log_path.read_text(encoding="utf-8", errors="replace").replace("\r", "\n").splitlines()
        if "Predicting[" in line
    ]
    if not lines:
        raise RuntimeError("Cannot identify the main suite's current dataset")
    latest = lines[-1]
    if DATASET in latest:
        raise RuntimeError("Main suite has already reached GPQA-Diamond; cache merge is too late")
    return latest[-500:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output-dir", type=Path, required=True)
    parser.add_argument("--main-output-dir", type=Path, required=True)
    parser.add_argument("--main-pid", type=int, required=True)
    parser.add_argument("--main-log", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    receipt_path = args.receipt.resolve()
    if receipt_path.exists():
        raise FileExistsError(f"Refusing to overwrite merge receipt: {receipt_path}")
    source_dir = args.source_output_dir.resolve(strict=True)
    main_dir = args.main_output_dir.resolve(strict=True)
    source_config = json.loads((source_dir / "evalscope_config.json").read_text(encoding="utf-8"))
    main_config = json.loads((main_dir / "evalscope_config.json").read_text(encoding="utf-8"))
    model_path, model_id = validate_configs(source_config, main_config)
    stage = validate_main_stage(args.main_pid, args.main_log.resolve(strict=True))

    source_pred = cache_file(source_dir, "predictions", model_id)
    source_review = cache_file(source_dir, "reviews", model_id)
    canonical_pred = cache_file(main_dir, "predictions", model_id)
    canonical_review = cache_file(main_dir, "reviews", model_id)
    source_predictions = read_jsonl(source_pred)
    source_reviews = read_jsonl(source_review)
    validate_rows(source_predictions, model_path)
    validate_rows(source_reviews)
    current_predictions = read_jsonl(canonical_pred) if canonical_pred.exists() else []
    current_reviews = read_jsonl(canonical_review) if canonical_review.exists() else []
    merged_predictions = combine_rows(current_predictions, source_predictions, model_path)
    merged_reviews = combine_rows(current_reviews, source_reviews)
    if canonical_pred.exists() or canonical_review.exists():
        raise RuntimeError("Canonical GPQA caches already exist; refusing to overwrite the live suite")

    atomic_jsonl(canonical_pred, merged_predictions)
    try:
        atomic_jsonl(canonical_review, merged_reviews)
    except BaseException:
        canonical_pred.unlink(missing_ok=True)
        raise

    receipt = {
        "status": "complete",
        "merged_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset": DATASET,
        "model_id": model_id,
        "model_path": model_path,
        "main_pid": args.main_pid,
        "main_stage_evidence": stage,
        "sample_count": EXPECTED_COUNT,
        "prediction_cache": str(canonical_pred),
        "prediction_sha256": sha256(canonical_pred),
        "review_cache": str(canonical_review),
        "review_sha256": sha256(canonical_review),
        "source_output_dir": str(source_dir),
        "source_prediction_sha256": sha256(source_pred),
        "source_review_sha256": sha256(source_review),
        "final_metric_source": "main EvalScope full-suite report after cache reuse",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
