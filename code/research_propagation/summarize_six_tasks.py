#!/usr/bin/env python3
"""Merge six-task evaluation files and compute paired accuracy deltas."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Keep the command usable exactly as documented from the repository root,
# without requiring callers to remember a PYTHONPATH override.
if __package__ in (None, ""):
    code_root = Path(__file__).resolve().parents[1]
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

from research_propagation.evaluate_six_tasks import PRIMARY_METRICS, TASKS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="MODEL_KEY=JSON_PATH; repeatable")
    parser.add_argument("--baseline-key", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def _extract_task_metrics(payload: dict[str, Any], key: str) -> dict[str, Any]:
    if payload.get("model_key") == key and "task_metrics" in payload:
        return payload["task_metrics"]
    results = payload.get("results", {})
    if key in results and "task_metrics" in results[key]:
        return results[key]["task_metrics"]
    raise RuntimeError(f"Could not locate task metrics for {key}")


def _parse_inputs(specs: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"Invalid --input: {spec}")
        key, raw_path = spec.split("=", 1)
        if not key or key in parsed:
            raise ValueError(f"Invalid or duplicate model key: {key!r}")
        parsed[key] = Path(raw_path)
    return parsed


def _normalized_score(task: str, item: dict[str, Any]) -> tuple[str, float]:
    raw = item.get("raw", {})
    for metric in PRIMARY_METRICS[task]:
        if metric in raw:
            return metric, float(raw[metric])
    stored_metric = item.get("primary_metric")
    if stored_metric in PRIMARY_METRICS[task]:
        return stored_metric, float(item["primary_score"])
    raise RuntimeError(f"No protocol accuracy metric for {task}: {sorted(raw)}")


def build_summary(inputs: dict[str, Path], baseline_key: str) -> dict[str, Any]:
    if baseline_key not in inputs:
        raise ValueError(f"baseline key {baseline_key!r} is not present in inputs")
    models: dict[str, Any] = {}
    for key, path in inputs.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if tuple(payload.get("tasks", ())) != TASKS:
            raise RuntimeError(f"Task protocol mismatch in {path}")
        metrics = _extract_task_metrics(payload, key)
        missing = [task for task in TASKS if task not in metrics]
        if missing:
            raise RuntimeError(f"Incomplete result for {key}: {missing}")
        normalized = {task: _normalized_score(task, metrics[task]) for task in TASKS}
        scores = {task: score for task, (_, score) in normalized.items()}
        models[key] = {
            "source": str(path),
            "scores": scores,
            "metrics": {task: metric for task, (metric, _) in normalized.items()},
            "macro_average": sum(scores.values()) / len(TASKS),
        }

    baseline = models[baseline_key]
    for key, model in models.items():
        model["delta_vs_baseline"] = {
            task: model["scores"][task] - baseline["scores"][task] for task in TASKS
        }
        model["macro_delta_vs_baseline"] = model["macro_average"] - baseline["macro_average"]
        model["wins_ties_losses_vs_baseline"] = {
            "wins": sum(model["scores"][task] > baseline["scores"][task] for task in TASKS),
            "ties": sum(model["scores"][task] == baseline["scores"][task] for task in TASKS),
            "losses": sum(model["scores"][task] < baseline["scores"][task] for task in TASKS),
        }
    return {"tasks": list(TASKS), "baseline_key": baseline_key, "models": models}


def main() -> None:
    args = parse_args()
    summary = build_summary(_parse_inputs(args.input), args.baseline_key)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
