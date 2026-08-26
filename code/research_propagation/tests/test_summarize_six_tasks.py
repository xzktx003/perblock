from __future__ import annotations

import json

import pytest

from research_propagation.evaluate_six_tasks import PRIMARY_METRICS, TASKS
from research_propagation.summarize_six_tasks import _extract_task_metrics, _normalized_score, build_summary


def _payload(key: str, scores: list[float]) -> dict:
    return {
        "tasks": list(TASKS),
        "model_key": key,
        "task_metrics": {
            task: {
                "primary_metric": PRIMARY_METRICS[task][0],
                "primary_score": score,
            }
            for task, score in zip(TASKS, scores, strict=True)
        },
    }


def test_extract_supports_native_and_legacy_schemas() -> None:
    metrics = {"arc_challenge": {"primary_score": 0.5}}
    assert _extract_task_metrics({"model_key": "a", "task_metrics": metrics}, "a") == metrics
    assert _extract_task_metrics({"results": {"a": {"task_metrics": metrics}}}, "a") == metrics


def test_normalized_score_repairs_legacy_arc_easy_metric_choice() -> None:
    item = {
        "primary_metric": "acc,none",
        "primary_score": 0.77,
        "raw": {"acc,none": 0.77, "acc_norm,none": 0.75},
    }
    assert _normalized_score("arc_easy", item) == ("acc_norm,none", 0.75)


def test_build_summary_computes_paired_deltas(tmp_path) -> None:
    baseline = tmp_path / "baseline.json"
    candidate = tmp_path / "candidate.json"
    baseline.write_text(json.dumps(_payload("base", [0.4] * 6)), encoding="utf-8")
    candidate.write_text(json.dumps(_payload("candidate", [0.5] * 6)), encoding="utf-8")

    summary = build_summary({"base": baseline, "candidate": candidate}, "base")
    result = summary["models"]["candidate"]
    assert result["macro_delta_vs_baseline"] == pytest.approx(0.1)
    assert result["wins_ties_losses_vs_baseline"] == {"wins": 6, "ties": 0, "losses": 0}


def test_build_summary_rejects_incomplete_results(tmp_path) -> None:
    path = tmp_path / "incomplete.json"
    payload = _payload("base", [0.4] * 6)
    del payload["task_metrics"]["piqa"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Incomplete result"):
        build_summary({"base": path}, "base")
