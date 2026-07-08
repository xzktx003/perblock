#!/usr/bin/env python3

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any


EXPECTED_TASKS = ["pubmedqa", "medqa", "humaneval"]
QUANT_MODELS = {
    "wikitext2": "research/research-20260424/results/models/wikitext2/autoround",
    "gpqa": "research/research-20260506/results/models/gpqa/autoround",
    "gsm8k_train": "research/research-20260506/results/models/gsm8k_train/autoround",
    "humaneval": "research/research-20260506/results/models/humaneval/autoround",
    "mmlu_val": "research/research-20260506/results/models/mmlu_val/autoround",
    "existing_mix4": "research/research-20260506/results/models/existing_mix4/autoround",
}
MODEL_ORDER = ["fp", *QUANT_MODELS.keys()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a corrected conventional external eval payload.")
    parser.add_argument("--fp-source", required=True)
    parser.add_argument("--gpqa-source", required=True)
    parser.add_argument("--wikitext2-source", required=True)
    parser.add_argument("--missing4-source", required=True)
    parser.add_argument("--model-source", action="append", default=[])
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--allow-missing-models", action="store_true")
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_model_sources(items: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise RuntimeError(f"Invalid --model-source value: {item}")
        model_name, path = item.split("=", 1)
        model_name = model_name.strip()
        path = path.strip()
        if model_name not in QUANT_MODELS:
            raise RuntimeError(f"Unknown model in --model-source: {model_name}")
        overrides[model_name] = path
    return overrides


def validate_tasks(payload: dict[str, Any], path: str | Path) -> None:
    tasks = list(payload.get("tasks", []))
    missing = [task for task in EXPECTED_TASKS if task not in tasks]
    if missing:
        raise RuntimeError(f"Missing tasks in {path}: {missing}")


def extract_result(payload: dict[str, Any], model_name: str, path: str | Path) -> dict[str, Any]:
    result = payload.get("results", {}).get(model_name)
    if result is None:
        raise RuntimeError(f"Missing results.{model_name} in {path}")
    task_metrics = result.get("task_metrics", {})
    missing = [task for task in EXPECTED_TASKS if task not in task_metrics]
    if missing:
        raise RuntimeError(f"Missing task metrics for {model_name} in {path}: {missing}")
    return result


def maybe_extract_result(
    payload: dict[str, Any],
    model_name: str,
    path: str | Path,
    allow_missing_models: bool,
) -> dict[str, Any] | None:
    try:
        return extract_result(payload, model_name, path)
    except RuntimeError:
        if allow_missing_models:
            return None
        raise


def trim_result(result: dict[str, Any]) -> dict[str, Any]:
    task_metrics = result.get("task_metrics", {})
    return {
        "task_metrics": {
            task_name: deepcopy(task_metrics[task_name])
            for task_name in EXPECTED_TASKS
        }
    }


def add_summary_fields(results: dict[str, dict[str, Any]]) -> None:
    fp_scores = {
        task_name: float(results["fp"]["task_metrics"][task_name]["primary_score"])
        for task_name in EXPECTED_TASKS
    }
    for payload in results.values():
        task_metrics = payload["task_metrics"]
        deltas = []
        relative_deltas = []
        runtimes = []
        for task_name in EXPECTED_TASKS:
            metric = task_metrics[task_name]
            score = float(metric["primary_score"])
            fp_score = fp_scores[task_name]
            gap = score - fp_score
            relative_gap = gap / max(abs(fp_score), 1e-12)
            metric["gap_vs_fp"] = gap
            metric["relative_gap_vs_fp"] = relative_gap
            deltas.append(gap)
            relative_deltas.append(relative_gap)
            runtimes.append(float(metric["elapsed_seconds"]))
        payload["raw"] = {
            task_name: task_metrics[task_name].get("raw")
            for task_name in EXPECTED_TASKS
        }
        payload["mean_primary_score"] = float(
            sum(float(task_metrics[task_name]["primary_score"]) for task_name in EXPECTED_TASKS) / len(EXPECTED_TASKS)
        )
        payload["mean_gap_vs_fp"] = float(sum(deltas) / len(deltas))
        payload["mean_relative_gap_vs_fp"] = float(sum(relative_deltas) / len(relative_deltas))
        payload["mean_task_elapsed_seconds"] = float(sum(runtimes) / len(runtimes))
        payload["max_task_elapsed_seconds"] = float(max(runtimes))


def build_model_rows(fp_source: dict[str, Any], quant_models: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    fp_model = fp_source.get("fp_model")
    rows.append({"name": "fp", "path": fp_model})
    for model_name, model_path in quant_models.items():
        rows.append({"name": model_name, "path": model_path})
    return rows


def main() -> None:
    args = parse_args()

    fp_source = read_json(args.fp_source)
    gpqa_source = read_json(args.gpqa_source)
    wikitext2_source = read_json(args.wikitext2_source)
    missing4_source = read_json(args.missing4_source)
    model_source_overrides = parse_model_sources(args.model_source)
    override_payloads = {model_name: read_json(path) for model_name, path in model_source_overrides.items()}

    for path, payload in [
        (args.fp_source, fp_source),
        (args.gpqa_source, gpqa_source),
        (args.wikitext2_source, wikitext2_source),
        (args.missing4_source, missing4_source),
    ]:
        validate_tasks(payload, path)
    for model_name, payload in override_payloads.items():
        validate_tasks(payload, model_source_overrides[model_name])

    fp_model = fp_source.get("fp_model")
    if not fp_model:
        raise RuntimeError(f"Missing fp_model in {args.fp_source}")
    for path, payload in [
        (args.gpqa_source, gpqa_source),
        (args.wikitext2_source, wikitext2_source),
        (args.missing4_source, missing4_source),
    ]:
        other_fp_model = payload.get("fp_model")
        if other_fp_model and other_fp_model != fp_model:
            raise RuntimeError(f"fp_model mismatch between {args.fp_source} and {path}")
    for model_name, payload in override_payloads.items():
        other_fp_model = payload.get("fp_model")
        if other_fp_model and other_fp_model != fp_model:
            raise RuntimeError(f"fp_model mismatch between {args.fp_source} and {model_source_overrides[model_name]}")

    results = {"fp": trim_result(extract_result(fp_source, "fp", args.fp_source))}

    source_specs = [
        ("wikitext2", wikitext2_source, args.wikitext2_source),
        ("gpqa", gpqa_source, args.gpqa_source),
        ("gsm8k_train", missing4_source, args.missing4_source),
        ("humaneval", missing4_source, args.missing4_source),
        ("mmlu_val", missing4_source, args.missing4_source),
        ("existing_mix4", missing4_source, args.missing4_source),
    ]
    for model_name, payload, path in source_specs:
        if model_name in override_payloads:
            payload = override_payloads[model_name]
            path = model_source_overrides[model_name]
        result = maybe_extract_result(payload, model_name, path, args.allow_missing_models)
        if result is None:
            continue
        results[model_name] = trim_result(result)

    add_summary_fields(results)

    quant_models = {
        model_name: QUANT_MODELS[model_name]
        for model_name in MODEL_ORDER
        if model_name != "fp" and model_name in results
    }
    model_order = [model_name for model_name in MODEL_ORDER if model_name in results]

    output = {
        "suite_name": "conventional_external_repaired",
        "suite_dir": "mixed_external",
        "fp_model": fp_model,
        "quant_models": quant_models,
        "tasks": EXPECTED_TASKS,
        "models": build_model_rows(fp_source, quant_models),
        "results": {model_name: results[model_name] for model_name in model_order},
    }

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()