#!/usr/bin/env python3
"""
collect_results.py — Aggregate evaluation results from HAAC experiments
and compare against prior methods (PWRGC, MMGDC, DTS, baselines).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_eval(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


def extract_eval_summary(payload: dict | None) -> dict | None:
    if not payload:
        return None
    if "average_score" in payload:
        return {
            "average_score": float(payload.get("average_score", 0.0)),
            "per_task": payload.get("per_task", {}),
        }
    results = payload.get("results")
    if isinstance(results, dict) and results:
        model_name, model_payload = next(iter(results.items()))
        task_metrics = model_payload.get("task_metrics", {})
        per_task = {
            task_name: float(task_payload.get("primary_score", 0.0))
            for task_name, task_payload in task_metrics.items()
        }
        return {
            "average_score": float(model_payload.get("overall_mean", 0.0)),
            "per_task": per_task,
            "model_name": model_name,
        }
    return None


BASELINE_NAMES = {
    "dts_concat": "DTS",
    "dts_warm_concat": "DTS-warm",
    "beam_v3": "beam_v3",
    "selfgen_gep": "selfgen_GEP",
    "existing_mix4": "existing_mix4",
    "wikitext2": "WikiText2",
    "gpqa": "GPQA",
    "mmlu": "MMLU",
    "mmgdc": "MMGDC",
}


def collect_model_results(results_dir: Path, model_tag: str,
                          baselines_dir: Path | None) -> dict:
    methods = {}

    # HAAC
    for variant in [f"{model_tag}_haac", f"{model_tag}_haac_manual"]:
        summary = extract_eval_summary(load_eval(results_dir / variant / "eval.json"))
        if summary:
            methods["HAAC"] = summary
            break

    # PWRGC (our ablation baseline)
    for variant in [f"{model_tag}_pwrgc", f"{model_tag}_pwrgc_manual"]:
        summary = extract_eval_summary(load_eval(results_dir / variant / "eval.json"))
        if summary:
            methods["PWRGC"] = summary
            break

    # Load baselines from previous experiments
    if baselines_dir and baselines_dir.exists():
        for subdir in baselines_dir.iterdir():
            if not subdir.is_dir():
                continue
            if not subdir.name.startswith(model_tag):
                continue
            eval_path = subdir / "eval.json"
            summary = extract_eval_summary(load_eval(eval_path))
            if summary:
                method_key = subdir.name.replace(f"{model_tag}_", "")
                display = BASELINE_NAMES.get(method_key, method_key)
                methods[display] = summary

    # Also check research-20260406 and 20260407 results
    for prev_root in [
        results_dir.parent.parent / "research-20260406" / "results",
        results_dir.parent.parent / "research-20260407" / "results",
    ]:
        if not prev_root.exists():
            continue
        for subdir in prev_root.iterdir():
            if not subdir.is_dir():
                continue
            # Match model tag patterns
            tag_variants = [model_tag, model_tag.replace("qwen3_", "qwen3_")]
            if not any(subdir.name.startswith(tv) for tv in tag_variants):
                continue
            eval_path = subdir / "eval.json"
            if not eval_path.exists():
                eval_path = subdir / "eval_results.json"
            summary = extract_eval_summary(load_eval(eval_path))
            if summary:
                method_key = subdir.name
                for tv in tag_variants:
                    method_key = method_key.replace(f"{tv}_", "")
                display = BASELINE_NAMES.get(method_key, method_key)
                if display not in methods:
                    methods[display] = summary

    return methods


MODEL_TAGS = [
    ("qwen3_06b", "Qwen3-0.6B"),
    ("qwen3_4b", "Qwen3-4B"),
    ("qwen3_8b", "Qwen3-8B"),
    ("qwen3_5_9b", "Qwen3.5-9B"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--baselines-dir", default=None)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    baselines_dir = Path(args.baselines_dir) if args.baselines_dir else None

    summary = {}
    for tag, display in MODEL_TAGS:
        methods = collect_model_results(results_dir, tag, baselines_dir)
        if methods:
            summary[display] = methods

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print comparison table
    print("\n" + "=" * 80)
    print("HAAC vs Baselines Comparison")
    print("=" * 80)

    for model_name, methods in summary.items():
        print(f"\n{model_name}:")
        print(f"  {'Method':<25} {'Avg Score':>10}")
        print(f"  {'-'*25} {'-'*10}")

        sorted_methods = sorted(methods.items(),
                                key=lambda x: x[1]["average_score"], reverse=True)
        for method, data in sorted_methods:
            score = data["average_score"]
            marker = " << HAAC" if method == "HAAC" else ""
            print(f"  {method:<25} {score*100:>9.2f}%{marker}")

    # Overall summary
    print(f"\n{'='*80}")
    print("Global Average (all models):")
    all_haac, all_pwrgc, count_h, count_p = 0.0, 0.0, 0, 0
    for _, methods in summary.items():
        if "HAAC" in methods:
            all_haac += methods["HAAC"]["average_score"]
            count_h += 1
        if "PWRGC" in methods:
            all_pwrgc += methods["PWRGC"]["average_score"]
            count_p += 1
    if count_h:
        print(f"  HAAC:  {all_haac/count_h*100:.2f}%")
    if count_p:
        print(f"  PWRGC: {all_pwrgc/count_p*100:.2f}%")
    if count_h and count_p:
        diff = (all_haac / count_h - all_pwrgc / count_p) * 100
        print(f"  HAAC - PWRGC: {diff:+.2f}%")

    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
