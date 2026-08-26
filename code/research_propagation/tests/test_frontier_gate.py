from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_propagation.frontier_gate import evaluate


TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _six_task(path: Path, score: float) -> Path:
    metrics = {}
    for task in TASKS:
        metric = "acc_norm,none" if task in {"arc_challenge", "arc_easy", "hellaswag"} else "acc,none"
        metrics[task] = {"raw": {metric: score}}
    return _write(
        path,
        {
            "tasks": list(TASKS),
            "results": {"model": {"task_metrics": metrics}},
        },
    )


def _aggregated_six_task(path: Path, score: float) -> Path:
    metrics = {}
    for task in TASKS:
        metric = "acc_norm,none" if task in {"arc_challenge", "arc_easy", "hellaswag"} else "acc,none"
        metrics[task] = {
            "primary_metric": metric,
            "primary_score": score,
            "raw": {metric: score},
        }
    return _write(path, {"tasks": list(TASKS), "task_metrics": metrics})


def test_frontier_gate_requires_all_metrics_to_pass(tmp_path: Path) -> None:
    args = argparse.Namespace(
        incumbent_validation=_write(tmp_path / "iv.json", {"perplexity": 10.0}),
        candidate_validation=_write(tmp_path / "cv.json", {"perplexity": 9.9}),
        incumbent_test=_write(tmp_path / "it.json", {"perplexity": 11.0}),
        candidate_test=_write(tmp_path / "ct.json", {"perplexity": 11.0}),
        incumbent_six_task=_six_task(tmp_path / "is.json", 0.6),
        candidate_six_task=_six_task(tmp_path / "cs.json", 0.61),
        min_validation_relative_improvement=0.005,
        max_test_relative_regression=0.0,
        max_six_task_regression=0.0,
    )
    result = evaluate(args)
    assert result["pass"]
    assert all(result["checks"].values())


def test_frontier_gate_rejects_accuracy_regression(tmp_path: Path) -> None:
    args = argparse.Namespace(
        incumbent_validation=_write(tmp_path / "iv.json", {"perplexity": 10.0}),
        candidate_validation=_write(tmp_path / "cv.json", {"perplexity": 9.0}),
        incumbent_test=_write(tmp_path / "it.json", {"perplexity": 11.0}),
        candidate_test=_write(tmp_path / "ct.json", {"perplexity": 10.0}),
        incumbent_six_task=_six_task(tmp_path / "is.json", 0.6),
        candidate_six_task=_six_task(tmp_path / "cs.json", 0.59),
        min_validation_relative_improvement=0.005,
        max_test_relative_regression=0.0,
        max_six_task_regression=0.0,
    )
    result = evaluate(args)
    assert not result["pass"]
    assert not result["checks"]["six_task_non_regression"]


def test_frontier_gate_accepts_aggregated_six_task_format(tmp_path: Path) -> None:
    args = argparse.Namespace(
        incumbent_validation=_write(tmp_path / "iv.json", {"perplexity": 10.0}),
        candidate_validation=_write(tmp_path / "cv.json", {"perplexity": 9.9}),
        incumbent_test=_write(tmp_path / "it.json", {"perplexity": 11.0}),
        candidate_test=_write(tmp_path / "ct.json", {"perplexity": 11.0}),
        incumbent_six_task=_six_task(tmp_path / "is.json", 0.6),
        candidate_six_task=_aggregated_six_task(tmp_path / "cs.json", 0.61),
        min_validation_relative_improvement=0.005,
        max_test_relative_regression=0.0,
        max_six_task_regression=0.0,
    )
    result = evaluate(args)
    assert result["pass"]
    assert result["candidate_six_task_macro"] == 0.61
