#!/usr/bin/env python3
"""Safely publish a complete isolated EvalScope dataset cache into a live suite."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time


EXPECTED_VERSION = "1.4.1"
EXPECTED_GENERATION = {"max_tokens": 2048, "do_sample": False}
EXPECTED_FILES = {
    "gpqa_diamond": {"gpqa_diamond_default.jsonl": 198},
    "piqa": {"piqa_default.jsonl": 1838},
    "math_500": {
        "math_500_Level 1.jsonl": 43,
        "math_500_Level 2.jsonl": 90,
        "math_500_Level 3.jsonl": 105,
        "math_500_Level 4.jsonl": 128,
        "math_500_Level 5.jsonl": 134,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_files(dataset: str) -> dict[str, int]:
    try:
        return EXPECTED_FILES[dataset]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset: {dataset}") from exc


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(path)
    # JSONL records are delimited by LF.  str.splitlines() also treats Unicode
    # separators (e.g. U+2028) inside valid JSON strings as record boundaries.
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def validate_rows(rows: list[dict], count: int, model_path: str | None = None) -> None:
    ids = [int(row["index"]) for row in rows]
    expected = list(range(count))
    if len(ids) != count or sorted(ids) != expected or len(set(ids)) != count:
        raise RuntimeError(f"Expected exact sample IDs 0..{count - 1}; got {len(ids)} rows")
    if model_path is not None and any(row.get("model") != model_path for row in rows):
        raise RuntimeError("Prediction cache contains a different checkpoint path")


def normalized_model_path(config: dict) -> Path:
    return Path(config["model_args"]["model_path"]).resolve(strict=True)


def validate_configs(source: dict, main: dict, dataset: str) -> tuple[str, str]:
    if source.get("datasets") != [dataset] or dataset not in main.get("datasets", []):
        raise RuntimeError("Source must contain only the selected dataset and main suite must include it")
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
    for key in ("precision", "device_map", "attn_implementation", "enable_thinking"):
        if source.get("model_args", {}).get(key) != main.get("model_args", {}).get(key):
            raise RuntimeError(f"Model argument {key!r} differs")
    if source.get("dataset_args", {}).get(dataset) != main.get("dataset_args", {}).get(dataset):
        raise RuntimeError("Dataset arguments differ")
    return str(normalized_model_path(main)), str(main["model_id"])


def combine_rows(existing: list[dict], source: list[dict], count: int) -> list[dict]:
    current_ids = [int(row["index"]) for row in existing]
    source_ids = [int(row["index"]) for row in source]
    if len(current_ids) != len(set(current_ids)) or len(source_ids) != len(set(source_ids)):
        raise RuntimeError("Duplicate sample IDs in an EvalScope cache")
    if set(current_ids) & set(source_ids):
        raise RuntimeError("Refusing to overwrite already cached sample IDs")
    merged = sorted(existing + source, key=lambda row: int(row["index"]))
    ids = [int(row["index"]) for row in merged]
    if ids != list(range(count)):
        raise RuntimeError(f"Merged cache is incomplete: {len(ids)}/{count} unique IDs")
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


def validate_main_stage(pid: int, log_path: Path, dataset: str) -> str:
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
    if dataset in latest:
        raise RuntimeError(f"Main suite has already reached {dataset}; cache merge is too late")
    return latest[-500:]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(EXPECTED_FILES), required=True)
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
    model_path, model_id = validate_configs(source_config, main_config, args.dataset)
    stage = validate_main_stage(args.main_pid, args.main_log.resolve(strict=True), args.dataset)

    pred_rows: dict[str, list[dict]] = {}
    review_rows: dict[str, list[dict]] = {}
    source_paths: dict[str, dict[str, Path]] = {"predictions": {}, "reviews": {}}
    for folder, target in (("predictions", pred_rows), ("reviews", review_rows)):
        base = source_dir / folder / model_id
        for filename, count in expected_files(args.dataset).items():
            path = base / filename
            rows = read_jsonl(path)
            validate_rows(rows, count, model_path if folder == "predictions" else None)
            target[filename] = rows
            source_paths[folder][filename] = path

    for folder in ("predictions", "reviews"):
        main_base = main_dir / folder / model_id
        conflicting = [main_base / name for name in expected_files(args.dataset) if (main_base / name).exists()]
        if conflicting:
            raise RuntimeError(f"Canonical {args.dataset} cache already exists; refusing overwrite: {conflicting}")

    created: list[Path] = []
    merged_manifest = {}
    try:
        for filename, count in expected_files(args.dataset).items():
            pred_path = main_dir / "predictions" / model_id / filename
            review_path = main_dir / "reviews" / model_id / filename
            pred_merge = combine_rows([], pred_rows[filename], count)
            review_merge = combine_rows([], review_rows[filename], count)
            atomic_jsonl(pred_path, pred_merge)
            created.append(pred_path)
            atomic_jsonl(review_path, review_merge)
            created.append(review_path)
            merged_manifest[filename] = {
                "sample_count": count,
                "prediction_cache": str(pred_path),
                "prediction_sha256": sha256(pred_path),
                "review_cache": str(review_path),
                "review_sha256": sha256(review_path),
                "source_prediction_sha256": sha256(source_paths["predictions"][filename]),
                "source_review_sha256": sha256(source_paths["reviews"][filename]),
            }
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise

    receipt = {
        "status": "complete",
        "merged_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "model_id": model_id,
        "model_path": model_path,
        "main_pid": args.main_pid,
        "main_stage_evidence": stage,
        "sample_count": sum(expected_files(args.dataset).values()),
        "caches": merged_manifest,
        "source_output_dir": str(source_dir),
        "final_metric_source": "main EvalScope full-suite report after cache reuse",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
