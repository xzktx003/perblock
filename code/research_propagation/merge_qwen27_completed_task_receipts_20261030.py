#!/usr/bin/env python3
"""Merge verified Qwen3.8-27B per-task receipts before resuming HellaSwag."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


TASK_COUNTS = {
    "arc_challenge": 1172,
    "arc_easy": 2376,
    "hellaswag": 40168,
    "lambada_openai": 5153,
    "piqa": 1838,
    "winogrande": 1267,
}
MERGE_TASKS = ("lambada_openai", "piqa", "winogrande")
MODEL_KEY = "qwen3_8_27b_spcr_e13_b0p35_g0p55"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_valid_jsonl(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            json.loads(line)
            count = line_number
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-json", type=Path, required=True)
    parser.add_argument("--subset-json", type=Path, required=True)
    parser.add_argument("--expected-model", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_path = args.base_json.resolve()
    subset_path = args.subset_json.resolve()
    base = read_json(base_path)
    subset = read_json(subset_path)

    for label, payload in (("base", base), ("subset", subset)):
        if payload.get("model_key") != MODEL_KEY:
            raise ValueError(f"{label} receipt model_key mismatch: {payload.get('model_key')!r}")
        if payload.get("model") != args.expected_model:
            raise ValueError(f"{label} receipt checkpoint path mismatch: {payload.get('model')!r}")
        if payload.get("lm_eval_version") != "0.4.4":
            raise ValueError(f"{label} receipt lm-eval version mismatch")

    if set(base.get("tasks", [])) != set(TASK_COUNTS):
        raise ValueError("base receipt does not describe the required six-task suite")
    if set(subset.get("tasks", [])) != set(MERGE_TASKS):
        raise ValueError("subset receipt does not match the three completed task receipts")

    base_samples = Path(base["samples_dir"])
    subset_samples = Path(subset["samples_dir"])
    merged = dict(base)
    merged_metrics = dict(base.get("task_metrics", {}))
    receipt_sources: dict[str, dict[str, Any]] = {}
    for task in MERGE_TASKS:
        metric = subset.get("task_metrics", {}).get(task)
        if not isinstance(metric, dict):
            raise ValueError(f"subset receipt lacks task metric {task}")
        if int(metric.get("num_examples", -1)) != TASK_COUNTS[task]:
            raise ValueError(f"sample count mismatch for {task}")
        source_sample = subset_samples / f"{task}.jsonl"
        target_sample = base_samples / f"{task}.jsonl"
        if not source_sample.is_file() or count_valid_jsonl(source_sample) != TASK_COUNTS[task]:
            raise ValueError(f"sample-level receipt is incomplete for {task}")
        if task in merged_metrics and merged_metrics[task] != metric:
            raise ValueError(f"existing task metric conflicts for {task}")
        if target_sample.exists():
            if file_sha256(target_sample) != file_sha256(source_sample):
                raise ValueError(f"existing sample-level receipt conflicts for {task}")
        else:
            target_sample.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_sample, target_sample)
        merged_metrics[task] = metric
        receipt_sources[task] = {
            "result_file": str(subset_path),
            "sample_file": str(source_sample),
            "sample_count": TASK_COUNTS[task],
            "sample_sha256": file_sha256(target_sample),
        }

    if set(merged_metrics) != {"arc_challenge", "arc_easy", *MERGE_TASKS}:
        raise ValueError(f"unexpected merged task set: {sorted(merged_metrics)}")
    for task in ("arc_challenge", "arc_easy"):
        metric = merged_metrics[task]
        if int(metric.get("num_examples", -1)) != TASK_COUNTS[task]:
            raise ValueError(f"base task sample count mismatch for {task}")
        sample_path = base_samples / f"{task}.jsonl"
        if not sample_path.is_file() or count_valid_jsonl(sample_path) != TASK_COUNTS[task]:
            raise ValueError(f"base sample-level receipt is incomplete for {task}")

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    backup_path = base_path.with_name(f"{base_path.stem}.before_merge_{stamp}.json")
    shutil.copy2(base_path, backup_path)
    scores = [float(merged_metrics[task]["primary_score"]) for task in merged_metrics]
    merged.update(
        task_metrics=merged_metrics,
        completed_tasks=len(merged_metrics),
        complete=False,
        macro_average_accuracy=sum(scores) / len(scores),
        merged_task_receipts={
            "merged_at": datetime.now().astimezone().isoformat(),
            "reason": "Reuse complete task receipts from the exact frozen checkpoint before evaluating the only missing main-table task, HellaSwag.",
            "source_subset_json": str(subset_path),
            "checkpoint": args.expected_model,
            "tasks": receipt_sources,
            "base_backup": str(backup_path),
        },
    )
    temporary = base_path.with_name(base_path.name + ".tmp")
    temporary.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(base_path)
    print(json.dumps({
        "output": str(base_path),
        "backup": str(backup_path),
        "completed_tasks": merged["completed_tasks"],
        "pending_tasks": [task for task in TASK_COUNTS if task not in merged_metrics],
        "provisional_average": merged["macro_average_accuracy"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
