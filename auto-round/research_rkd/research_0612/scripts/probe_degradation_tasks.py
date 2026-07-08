#!/usr/bin/env python3
"""Probe test sets where W4-MSE degrades significantly vs FP (research_0612).
Runs FP and W4-MSE on candidate tasks to find 2-3 with gap > 3%."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
LEGACY = WORKSPACE_ROOT / "research" / "research-20260403" / "scripts"
for p in (str(WORKSPACE_ROOT), str(LEGACY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_utils import enable_transformers_source
TRANSFORMERS_SRC = WORKSPACE_ROOT / "research" / "research-20260406" / "third_party" / "transformers_main"
enable_transformers_source(str(TRANSFORMERS_SRC))

from auto_round.eval.evaluation import simple_evaluate_user_model
from model_utils import load_tokenizer_and_model

CANDIDATE_TASKS = ["ifeval", "gpqa", "winogrande", "hellaswag", "boolq", "piqa"]

PRIMARY_METRIC = {
    "ifeval": "prompt_level_strict_acc,none",
    "gpqa": "acc_norm,none",
    "winogrande": "acc,none",
    "hellaswag": "acc_norm,none",
    "boolq": "acc,none",
    "piqa": "acc,none",
}


def evaluate_model(model_path, tasks, device_map="0", batch_size=32):
    tokenizer, model = load_tokenizer_and_model(model_path, device_map=device_map)
    results = simple_evaluate_user_model(
        model=model,
        tokenizer=tokenizer,
        tasks=tasks,
        batch_size=batch_size,
    )
    scores = {}
    if "results" in results:
        for task_name, task_res in results["results"].items():
            clean_name = task_name.split(",")[0] if "," in task_name else task_name
            for metric_key in (PRIMARY_METRIC.get(clean_name, ""), "acc,none", "acc_norm,none",
                               "exact_match,flexible-extract", "prompt_level_strict_acc,none"):
                if metric_key and metric_key in task_res:
                    scores[clean_name] = task_res[metric_key]
                    break
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp-model", default="/data01/datasets/Qwen3-8B")
    parser.add_argument("--w4-model", required=True, help="Path to W4-MSE quantized model")
    parser.add_argument("--tasks", default=",".join(CANDIDATE_TASKS))
    parser.add_argument("--device-map", default="0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    tasks = args.tasks.split(",")
    output_dir = Path(args.output) if args.output else Path(__file__).resolve().parents[1] / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Evaluating FP model ===")
    fp_scores = evaluate_model(args.fp_model, tasks, args.device_map, args.batch_size)
    print(f"FP scores: {fp_scores}")

    print("\n=== Evaluating W4-MSE model ===")
    w4_scores = evaluate_model(args.w4_model, tasks, args.device_map, args.batch_size)
    print(f"W4 scores: {w4_scores}")

    print("\n=== Degradation Analysis ===")
    degradation = {}
    for task in tasks:
        fp_s = fp_scores.get(task, None)
        w4_s = w4_scores.get(task, None)
        if fp_s is not None and w4_s is not None:
            gap = fp_s - w4_s
            degradation[task] = {"fp": fp_s, "w4_mse": w4_s, "gap": gap, "gap_pct": gap * 100}
            marker = " *** HIGH DEGRADATION ***" if gap > 0.03 else ""
            print(f"  {task}: FP={fp_s:.4f} W4={w4_s:.4f} gap={gap:.4f} ({gap*100:.2f}%){marker}")

    sorted_tasks = sorted(degradation.items(), key=lambda x: -x[1]["gap"])
    selected = [t for t, info in sorted_tasks if info["gap"] > 0.02][:3]
    print(f"\nSelected high-degradation tasks: {selected}")

    result = {"fp_scores": fp_scores, "w4_scores": w4_scores,
              "degradation": degradation, "selected_tasks": selected}
    out_path = output_dir / "degradation_probe.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
