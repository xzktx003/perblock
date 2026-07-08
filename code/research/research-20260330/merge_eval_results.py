#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge multiple evaluate_external_lm_tasks outputs.")
    parser.add_argument("--eval-file", action="append", required=True, help="Evaluation JSON file. Repeatable.")
    parser.add_argument("--out-file", required=True, help="Merged output JSON file.")
    return parser.parse_args()


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def same_numeric(left: Any, right: Any, tol: float = 1e-12) -> bool:
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=tol)
    except (TypeError, ValueError):
        return False


def metrics_equivalent(existing: dict[str, Any], incoming: dict[str, Any]) -> bool:
    keys_to_compare = [
        "primary_metric",
        "primary_score",
        "num_examples",
        "num_correct",
    ]
    for key in keys_to_compare:
        if key not in existing and key not in incoming:
            continue
        if key not in existing or key not in incoming:
            return False
        left = existing[key]
        right = incoming[key]
        if isinstance(left, (int, float)) or isinstance(right, (int, float)):
            if not same_numeric(left, right):
                return False
        elif left != right:
            return False

    existing_raw = existing.get("raw")
    incoming_raw = incoming.get("raw")
    if existing_raw is not None or incoming_raw is not None:
        if existing_raw is None or incoming_raw is None:
            return False
        if existing_raw != incoming_raw:
            return False
    return True


def merge_task_metrics(target: dict[str, Any], source: dict[str, Any], file_path: str) -> None:
    for model_name, payload in source["results"].items():
        model_bucket = target.setdefault(model_name, {"task_metrics": {}, "source_files": []})
        model_bucket["source_files"].append(file_path)
        for task_name, metrics in payload["task_metrics"].items():
            if task_name in model_bucket["task_metrics"]:
                existing = model_bucket["task_metrics"][task_name]
                if not metrics_equivalent(existing, metrics):
                    raise RuntimeError(
                        f"Conflicting metrics for model={model_name}, task={task_name} between files."
                    )
            else:
                model_bucket["task_metrics"][task_name] = metrics


def compute_summaries(results: dict[str, Any], tasks: list[str]) -> None:
    fp_scores = {task: float(results["fp"]["task_metrics"][task]["primary_score"]) for task in tasks}
    for model_name, payload in results.items():
        task_metrics = payload["task_metrics"]
        deltas: list[float] = []
        relative_deltas: list[float] = []
        task_runtimes: list[float] = []
        for task_name in tasks:
            metric = task_metrics[task_name]
            score = float(metric["primary_score"])
            fp_score = fp_scores[task_name]
            gap = score - fp_score
            relative_gap = gap / max(abs(fp_score), 1e-12)
            metric["gap_vs_fp"] = gap
            metric["relative_gap_vs_fp"] = relative_gap
            deltas.append(gap)
            relative_deltas.append(relative_gap)
            task_runtimes.append(float(metric["elapsed_seconds"]))
        payload["raw"] = {task_name: task_metrics[task_name]["raw"] for task_name in tasks}
        payload["mean_primary_score"] = float(sum(task_metrics[task]["primary_score"] for task in tasks) / len(tasks))
        payload["mean_gap_vs_fp"] = float(sum(deltas) / len(deltas))
        payload["mean_relative_gap_vs_fp"] = float(sum(relative_deltas) / len(relative_deltas))
        payload["mean_task_elapsed_seconds"] = float(sum(task_runtimes) / len(task_runtimes))
        payload["max_task_elapsed_seconds"] = float(max(task_runtimes))


def main() -> None:
    args = parse_args()
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    merged_results: dict[str, Any] = {}
    fp_model: str | None = None
    quant_models: dict[str, str] = {}
    tasks_seen: set[str] = set()

    for file_path in args.eval_file:
        payload = load_json(file_path)
        if fp_model is None:
            fp_model = payload["fp_model"]
        elif fp_model != payload["fp_model"]:
            raise RuntimeError(f"Mismatched fp_model in {file_path}: {payload['fp_model']}")
        quant_models.update(payload.get("quant_models", {}))
        tasks_seen.update(payload.get("tasks", []))
        merge_task_metrics(merged_results, payload, file_path)

    tasks = sorted(tasks_seen)
    if "fp" not in merged_results:
        raise RuntimeError("Merged results do not contain fp metrics.")
    for model_name, payload in merged_results.items():
        missing_tasks = [task for task in tasks if task not in payload["task_metrics"]]
        if missing_tasks:
            raise RuntimeError(f"Model {model_name} is missing tasks: {missing_tasks}")

    compute_summaries(merged_results, tasks)

    merged_payload = {
        "fp_model": fp_model,
        "quant_models": quant_models,
        "tasks": tasks,
        "results": merged_results,
        "source_eval_files": args.eval_file,
    }
    out_file.write_text(json.dumps(merged_payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()