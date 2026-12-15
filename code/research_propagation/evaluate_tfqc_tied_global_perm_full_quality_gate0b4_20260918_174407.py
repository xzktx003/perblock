#!/usr/bin/env python3
"""Gate the frozen tied global permutation with full paired quality evaluations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


EXPECTED_SEQLEN = 2048
EXPECTED_C4_SEGMENTS = 128
MIN_WIKITEXT_TEST_SEGMENTS = 100
EXPECTED_TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)
EXPECTED_PRIMARY_METRICS = {
    "arc_challenge": "acc_norm,none",
    "arc_easy": "acc_norm,none",
    "hellaswag": "acc_norm,none",
    "lambada_openai": "acc,none",
    "piqa": "acc,none",
    "winogrande": "acc,none",
}
EXPECTED_EXAMPLES = {
    "arc_challenge": 1172,
    "arc_easy": 2376,
    "hellaswag": 10042,
    "lambada_openai": 5153,
    "piqa": 1838,
    "winogrande": 1267,
}


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _positive_int(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _segment_signature(payload: dict[str, Any]) -> list[tuple[Any, Any, Any]]:
    segments = payload.get("segment_results")
    if not isinstance(segments, list):
        return []
    return [
        (item.get("segment"), item.get("tokens"), item.get("input_sha256"))
        for item in segments
        if isinstance(item, dict)
    ]


def _valid_hashes(payload: dict[str, Any]) -> bool:
    segments = payload.get("segment_results")
    if not isinstance(segments, list) or not segments:
        return False
    for item in segments:
        if not isinstance(item, dict):
            return False
        value = item.get("input_sha256")
        if not isinstance(value, str) or len(value) != 64:
            return False
        try:
            int(value, 16)
        except ValueError:
            return False
    return True


def _ppl_protocol(
    payload: dict[str, Any],
    *,
    dataset: str,
    min_segments: int = 1,
    exact_segments: int | None = None,
    expected_physical_gpu: str = "1",
) -> bool:
    segments = _positive_int(payload.get("segments"))
    tokens = _positive_int(payload.get("tokens"))
    perplexity = _finite_float(payload.get("perplexity"))
    if segments is None or tokens is None or perplexity is None or perplexity <= 0:
        return False
    if segments < min_segments or (exact_segments is not None and segments != exact_segments):
        return False
    return (
        payload.get("dataset") == dataset
        and payload.get("seqlen") == EXPECTED_SEQLEN
        and payload.get("dtype") == "bfloat16"
        and payload.get("loader") == "transformers"
        and payload.get("physical_gpu") == expected_physical_gpu
        and len(_segment_signature(payload)) == segments
        and _valid_hashes(payload)
    )


def _paired_ppl_inputs(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    return (
        baseline.get("dataset") == candidate.get("dataset")
        and baseline.get("seqlen") == candidate.get("seqlen")
        and baseline.get("segments") == candidate.get("segments")
        and baseline.get("tokens") == candidate.get("tokens")
        and _segment_signature(baseline) == _segment_signature(candidate)
    )


def _ppl_change_percent(baseline: dict[str, Any], candidate: dict[str, Any]) -> float | None:
    baseline_ppl = _finite_float(baseline.get("perplexity"))
    candidate_ppl = _finite_float(candidate.get("perplexity"))
    if baseline_ppl is None or baseline_ppl <= 0 or candidate_ppl is None:
        return None
    return 100.0 * (candidate_ppl / baseline_ppl - 1.0)


def _audit_summary(
    audit: dict[str, Any],
    *,
    expected_model: str,
) -> tuple[bool, float | None]:
    assumptions = audit.get("assumptions")
    packed = audit.get("packed_checkpoint")
    if not isinstance(assumptions, dict) or not isinstance(packed, dict):
        return False, None
    expected_path = Path(expected_model).resolve()
    reported_path = packed.get("path")
    path_matches = isinstance(reported_path, str) and Path(reported_path).resolve() == expected_path
    config_matches = assumptions.get("weight_bits") == 3 and assumptions.get("group_size") == 128
    bits = _finite_float(packed.get("effective_average_bits"))
    return path_matches and config_matches and bits is not None and bits > 0, bits


def _six_task_protocol(payload: dict[str, Any], *, expected_physical_gpu: str = "1") -> bool:
    task_metrics = payload.get("task_metrics")
    if not isinstance(task_metrics, dict):
        return False
    if (
        payload.get("complete") is not True
        or payload.get("tasks") != list(EXPECTED_TASKS)
        or set(task_metrics) != set(EXPECTED_TASKS)
        or payload.get("loader") != "transformers"
        or payload.get("dtype") != "bfloat16"
        or payload.get("batch_size") != 8
        or payload.get("physical_gpu") != expected_physical_gpu
    ):
        return False
    for task in EXPECTED_TASKS:
        item = task_metrics.get(task)
        if not isinstance(item, dict):
            return False
        if item.get("primary_metric") != EXPECTED_PRIMARY_METRICS[task]:
            return False
        if item.get("num_examples") != EXPECTED_EXAMPLES[task]:
            return False
        score = _finite_float(item.get("primary_score"))
        if score is None or score < 0.0 or score > 1.0:
            return False
    return True


def _task_inputs_align(baseline: dict[str, Any], candidate: dict[str, Any]) -> bool:
    base_metrics = baseline.get("task_metrics", {})
    candidate_metrics = candidate.get("task_metrics", {})
    return all(
        base_metrics[task].get("num_examples") == candidate_metrics[task].get("num_examples")
        and base_metrics[task].get("primary_metric") == candidate_metrics[task].get("primary_metric")
        for task in EXPECTED_TASKS
    )


def evaluate_full_quality_pair(
    *,
    baseline_wiki: dict[str, Any],
    candidate_wiki: dict[str, Any],
    baseline_c4: dict[str, Any],
    candidate_c4: dict[str, Any],
    baseline_six: dict[str, Any],
    candidate_six: dict[str, Any],
    baseline_audit: dict[str, Any],
    candidate_audit: dict[str, Any],
    baseline_model: str,
    candidate_model: str,
    max_bpw_gap: float = 0.05,
    max_wiki_ppl_regression_percent: float = 0.5,
    max_c4_ppl_regression_percent: float = 0.5,
    max_macro_accuracy_drop_points: float = 0.5,
    max_task_drop_points: float = 2.0,
    c4_segments: int = EXPECTED_C4_SEGMENTS,
    baseline_physical_gpu: str = "1",
    candidate_physical_gpu: str = "1",
) -> dict[str, Any]:
    base_wiki_ok = _ppl_protocol(
        baseline_wiki,
        dataset="wikitext-2-raw-v1:test",
        min_segments=MIN_WIKITEXT_TEST_SEGMENTS,
        expected_physical_gpu=baseline_physical_gpu,
    )
    candidate_wiki_ok = _ppl_protocol(
        candidate_wiki,
        dataset="wikitext-2-raw-v1:test",
        min_segments=MIN_WIKITEXT_TEST_SEGMENTS,
        expected_physical_gpu=candidate_physical_gpu,
    )
    base_c4_ok = _ppl_protocol(
        baseline_c4,
        dataset="allenai/c4:validation",
        exact_segments=c4_segments,
        expected_physical_gpu=baseline_physical_gpu,
    )
    candidate_c4_ok = _ppl_protocol(
        candidate_c4,
        dataset="allenai/c4:validation",
        exact_segments=c4_segments,
        expected_physical_gpu=candidate_physical_gpu,
    )
    base_six_ok = _six_task_protocol(baseline_six, expected_physical_gpu=baseline_physical_gpu)
    candidate_six_ok = _six_task_protocol(candidate_six, expected_physical_gpu=candidate_physical_gpu)
    base_audit_ok, base_bits = _audit_summary(baseline_audit, expected_model=baseline_model)
    candidate_audit_ok, candidate_bits = _audit_summary(candidate_audit, expected_model=candidate_model)
    wiki_change = _ppl_change_percent(baseline_wiki, candidate_wiki)
    c4_change = _ppl_change_percent(baseline_c4, candidate_c4)
    bpw_gap = abs(candidate_bits - base_bits) if candidate_bits is not None and base_bits is not None else None

    task_deltas: dict[str, float] = {}
    macro_delta: float | None = None
    if base_six_ok and candidate_six_ok and _task_inputs_align(baseline_six, candidate_six):
        for task in EXPECTED_TASKS:
            base_score = _finite_float(baseline_six["task_metrics"][task]["primary_score"])
            candidate_score = _finite_float(candidate_six["task_metrics"][task]["primary_score"])
            if base_score is None or candidate_score is None:
                task_deltas = {}
                break
            task_deltas[task] = 100.0 * (candidate_score - base_score)
        if len(task_deltas) == len(EXPECTED_TASKS):
            macro_delta = sum(task_deltas.values()) / len(task_deltas)

    checks = {
        "baseline_full_wikitext2_test_protocol": base_wiki_ok,
        "candidate_full_wikitext2_test_protocol": candidate_wiki_ok,
        "wikitext2_test_input_hashes_match": _paired_ppl_inputs(baseline_wiki, candidate_wiki),
        "baseline_c4_128x2048_protocol": base_c4_ok,
        "candidate_c4_128x2048_protocol": candidate_c4_ok,
        "c4_validation_input_hashes_match": _paired_ppl_inputs(baseline_c4, candidate_c4),
        "wikitext2_test_regression_within_limit": (
            wiki_change is not None and wiki_change <= max_wiki_ppl_regression_percent
        ),
        "c4_validation_regression_within_limit": (c4_change is not None and c4_change <= max_c4_ppl_regression_percent),
        "baseline_six_tasks_complete": base_six_ok,
        "candidate_six_tasks_complete": candidate_six_ok,
        "six_task_examples_and_metrics_match": (
            base_six_ok and candidate_six_ok and _task_inputs_align(baseline_six, candidate_six)
        ),
        "macro_accuracy_drop_within_limit": (
            macro_delta is not None and macro_delta >= -max_macro_accuracy_drop_points
        ),
        "every_task_drop_within_limit": (
            len(task_deltas) == len(EXPECTED_TASKS) and min(task_deltas.values()) >= -max_task_drop_points
        ),
        "baseline_w3g128_audit_matches_checkpoint": base_audit_ok,
        "candidate_w3g128_audit_matches_checkpoint": candidate_audit_ok,
        "packed_effective_bpw_gap_within_limit": (bpw_gap is not None and bpw_gap <= max_bpw_gap),
    }
    metrics = {
        "baseline_effective_bpw": base_bits,
        "candidate_effective_bpw": candidate_bits,
        "effective_bpw_gap": bpw_gap,
        "wikitext2_test": {
            "baseline_ppl": _finite_float(baseline_wiki.get("perplexity")),
            "candidate_ppl": _finite_float(candidate_wiki.get("perplexity")),
            "candidate_change_percent": wiki_change,
            "segments": baseline_wiki.get("segments"),
            "tokens": baseline_wiki.get("tokens"),
        },
        "c4_validation": {
            "baseline_ppl": _finite_float(baseline_c4.get("perplexity")),
            "candidate_ppl": _finite_float(candidate_c4.get("perplexity")),
            "candidate_change_percent": c4_change,
            "segments": baseline_c4.get("segments"),
            "tokens": baseline_c4.get("tokens"),
        },
        "six_tasks": {
            "macro_accuracy_delta_percentage_points": macro_delta,
            "per_task_delta_percentage_points": task_deltas,
        },
    }
    return {
        "passed": all(checks.values()),
        "thresholds": {
            "max_effective_bpw_gap": max_bpw_gap,
            "max_wikitext2_test_ppl_regression_percent": max_wiki_ppl_regression_percent,
            "max_c4_validation_ppl_regression_percent": max_c4_ppl_regression_percent,
            "max_macro_accuracy_drop_percentage_points": max_macro_accuracy_drop_points,
            "max_single_task_accuracy_drop_percentage_points": max_task_drop_points,
            "c4_segments": c4_segments,
        },
        "checks": checks,
        "metrics": metrics,
        "models": {"baseline": baseline_model, "candidate": candidate_model},
    }


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object at {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-wiki", type=Path, required=True)
    parser.add_argument("--candidate-wiki", type=Path, required=True)
    parser.add_argument("--baseline-c4", type=Path, required=True)
    parser.add_argument("--candidate-c4", type=Path, required=True)
    parser.add_argument("--baseline-six", type=Path, required=True)
    parser.add_argument("--candidate-six", type=Path, required=True)
    parser.add_argument("--baseline-audit", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--baseline-model", required=True)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bpw-gap", type=float, default=0.05)
    parser.add_argument("--max-wiki-ppl-regression-percent", type=float, default=0.5)
    parser.add_argument("--max-c4-ppl-regression-percent", type=float, default=0.5)
    parser.add_argument("--max-macro-accuracy-drop-points", type=float, default=0.5)
    parser.add_argument("--max-task-drop-points", type=float, default=2.0)
    parser.add_argument("--c4-segments", type=int, default=EXPECTED_C4_SEGMENTS)
    parser.add_argument("--baseline-physical-gpu", default="1")
    parser.add_argument("--candidate-physical-gpu", default="1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_full_quality_pair(
        baseline_wiki=_read(args.baseline_wiki),
        candidate_wiki=_read(args.candidate_wiki),
        baseline_c4=_read(args.baseline_c4),
        candidate_c4=_read(args.candidate_c4),
        baseline_six=_read(args.baseline_six),
        candidate_six=_read(args.candidate_six),
        baseline_audit=_read(args.baseline_audit),
        candidate_audit=_read(args.candidate_audit),
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
        max_bpw_gap=args.max_bpw_gap,
        max_wiki_ppl_regression_percent=args.max_wiki_ppl_regression_percent,
        max_c4_ppl_regression_percent=args.max_c4_ppl_regression_percent,
        max_macro_accuracy_drop_points=args.max_macro_accuracy_drop_points,
        max_task_drop_points=args.max_task_drop_points,
        c4_segments=args.c4_segments,
        baseline_physical_gpu=args.baseline_physical_gpu,
        candidate_physical_gpu=args.candidate_physical_gpu,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
