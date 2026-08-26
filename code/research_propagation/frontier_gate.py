#!/usr/bin/env python3
"""Fail closed unless a quantized candidate improves the declared frontier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    code_root = Path(__file__).resolve().parents[1]
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

from research_propagation.evaluate_six_tasks import PRIMARY_METRICS, TASKS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent-validation", type=Path, required=True)
    parser.add_argument("--candidate-validation", type=Path, required=True)
    parser.add_argument("--incumbent-test", type=Path, required=True)
    parser.add_argument("--candidate-test", type=Path, required=True)
    parser.add_argument("--incumbent-six-task", type=Path, required=True)
    parser.add_argument("--candidate-six-task", type=Path, required=True)
    parser.add_argument("--min-validation-relative-improvement", type=float, default=0.0)
    parser.add_argument("--max-test-relative-regression", type=float, default=0.0)
    parser.add_argument("--max-six-task-regression", type=float, default=0.0)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _ppl(path: Path) -> float:
    value = float(_load(path)["perplexity"])
    if not value > 0.0:
        raise ValueError(f"invalid perplexity in {path}: {value}")
    return value


def _task_macro(path: Path) -> float:
    payload = _load(path)
    if tuple(payload.get("tasks", ())) != TASKS:
        raise RuntimeError(f"task protocol mismatch in {path}")
    task_metrics = payload.get("task_metrics")
    if task_metrics is None:
        results = payload.get("results", {})
        if len(results) != 1:
            raise RuntimeError(f"expected exactly one model result in {path}")
        task_metrics = next(iter(results.values())).get("task_metrics", {})
    if not isinstance(task_metrics, dict):
        raise RuntimeError(f"invalid task metrics in {path}")
    scores: list[float] = []
    for task in TASKS:
        item = task_metrics.get(task)
        if not isinstance(item, dict):
            raise RuntimeError(f"missing task {task} in {path}")
        raw = item.get("raw", {})
        for metric in PRIMARY_METRICS[task]:
            if metric in raw:
                scores.append(float(raw[metric]))
                break
        else:
            raise RuntimeError(f"missing protocol metric for {task} in {path}")
    return sum(scores) / len(scores)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    incumbent_validation = _ppl(args.incumbent_validation)
    candidate_validation = _ppl(args.candidate_validation)
    incumbent_test = _ppl(args.incumbent_test)
    candidate_test = _ppl(args.candidate_test)
    incumbent_macro = _task_macro(args.incumbent_six_task)
    candidate_macro = _task_macro(args.candidate_six_task)

    validation_relative_improvement = (
        incumbent_validation - candidate_validation
    ) / incumbent_validation
    test_relative_regression = (candidate_test - incumbent_test) / incumbent_test
    six_task_regression = incumbent_macro - candidate_macro
    checks = {
        "validation_improvement": validation_relative_improvement
        >= args.min_validation_relative_improvement,
        "test_non_regression": test_relative_regression <= args.max_test_relative_regression,
        "six_task_non_regression": six_task_regression <= args.max_six_task_regression,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "incumbent_validation_ppl": incumbent_validation,
        "candidate_validation_ppl": candidate_validation,
        "validation_relative_improvement": validation_relative_improvement,
        "incumbent_test_ppl": incumbent_test,
        "candidate_test_ppl": candidate_test,
        "test_relative_regression": test_relative_regression,
        "incumbent_six_task_macro": incumbent_macro,
        "candidate_six_task_macro": candidate_macro,
        "six_task_regression": six_task_regression,
    }


def main() -> None:
    result = evaluate(parse_args())
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
