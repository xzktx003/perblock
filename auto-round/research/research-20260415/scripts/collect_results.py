#!/usr/bin/env python3
"""Collect and compare quantization+eval results across models and calibration sets.

Reads eval_{model}_{calib}.json produced by quantize_and_eval.py.
Format: {"model":..., "calib":..., "tasks": {task_key: {metric: value, ...}, ...}}
"""

import argparse
import json
import os
import sys


# Task keys as they appear in lm-eval results (may have version suffix)
EVAL_TASKS = [
    "arc_challenge",
    "hellaswag",
    "piqa",
    "mmlu",
    "winogrande",
    "openbookqa",
]

# Preferred metric per task (all accuracy-based, higher is better)
METRIC_PREFERENCE = ["acc_norm,none", "acc,none", "acc_norm", "acc"]


def load_results(results_dir, models, calibs):
    """Load eval result JSONs."""
    data = {}
    for model in models:
        data[model] = {}
        for calib in calibs:
            fpath = os.path.join(results_dir, f"eval_{model}_{calib}.json")
            if os.path.isfile(fpath):
                with open(fpath) as f:
                    raw = json.load(f)
                # Support both old format (flat) and new format (nested under "tasks")
                data[model][calib] = raw.get("tasks", raw)
            else:
                data[model][calib] = None
    return data


def find_task_result(results_dict, task_name):
    """Find a task in the results dict, handling version suffixes."""
    if results_dict is None:
        return None
    # Exact match
    if task_name in results_dict:
        return results_dict[task_name]
    # Partial match (e.g., "arc_challenge" matches "arc_challenge - ...")
    for key in results_dict:
        if task_name in key.lower():
            return results_dict[key]
    return None


def extract_metric(task_results):
    """Get the best metric value from a task's result dict."""
    if not isinstance(task_results, dict):
        return None
    for m in METRIC_PREFERENCE:
        if m in task_results:
            return task_results[m]
    # Fallback: first numeric value
    for v in task_results.values():
        if isinstance(v, (int, float)):
            return v
    return None


def build_report(data, models, calibs):
    """Build comparison markdown report."""
    lines = ["# GSG Experiment Results\n"]
    lines.append(f"Eval tasks: {', '.join(EVAL_TASKS)}\n")
    lines.append(f"Calibration sets: {', '.join(calibs)}\n")

    for model in models:
        lines.append(f"\n## {model}\n")
        model_data = data.get(model, {})

        # Check if any results exist
        has_any = any(model_data.get(c) is not None for c in calibs)
        if not has_any:
            lines.append("_No results available._\n")
            continue

        # Header
        task_headers = [t.replace("_", " ").title()[:12] for t in EVAL_TASKS]
        header = "| Calib | " + " | ".join(task_headers) + " | **Avg** | Rank |"
        sep = "|" + "---|" * (len(EVAL_TASKS) + 3)
        lines.append(header)
        lines.append(sep)

        calib_avgs = {}
        rows = {}

        for calib in calibs:
            task_results = model_data.get(calib)
            values = {}
            for task in EVAL_TASKS:
                tr = find_task_result(task_results, task)
                values[task] = extract_metric(tr)

            # Format cells
            cells = []
            valid_vals = []
            for task in EVAL_TASKS:
                v = values[task]
                if v is None:
                    cells.append("—")
                else:
                    # Convert to percentage if < 1
                    pct = v * 100 if v <= 1.0 else v
                    cells.append(f"{pct:.1f}")
                    valid_vals.append(pct)

            avg = sum(valid_vals) / len(valid_vals) if valid_vals else 0.0
            calib_avgs[calib] = avg

            row = f"| **{calib}** | " + " | ".join(cells) + f" | **{avg:.2f}** | — |"
            rows[calib] = row

        # Assign ranks
        ranked = sorted(calib_avgs.items(), key=lambda x: x[1], reverse=True)
        rank_map = {c: r + 1 for r, (c, _) in enumerate(ranked)}

        for calib in calibs:
            row = rows.get(calib)
            if row is None:
                continue
            rank = rank_map.get(calib, "—")
            row = row.replace("| — |", f"| {rank} |", 1)  # Replace last "—" with rank
            if rank == 1:
                row = row.replace(f"**{calib}**", f"**{calib}** 🏆")
            lines.append(row)

        # Add delta row: GSG vs best baseline
        if "gsg" in calib_avgs:
            baseline_calibs = [c for c in calibs if c != "gsg"]
            best_baseline = max(baseline_calibs, key=lambda c: calib_avgs.get(c, 0))
            delta = calib_avgs["gsg"] - calib_avgs[best_baseline]
            lines.append(f"\n> GSG vs best baseline ({best_baseline}): "
                         f"{'**+' if delta >= 0 else ''}{delta:.2f}{'**' if delta >= 0 else ''} avg points")

    # Summary
    lines.append("\n\n## Summary\n")
    for model in models:
        model_data = data.get(model, {})
        if not any(model_data.get(c) is not None for c in calibs):
            continue
        best_calib = max(calibs, key=lambda c: _compute_avg(model_data.get(c)))
        avg = _compute_avg(model_data.get(best_calib))
        gsg_avg = _compute_avg(model_data.get("gsg"))
        lines.append(f"- **{model}**: Best = **{best_calib}** (avg={avg:.2f}%), GSG avg={gsg_avg:.2f}%")

    return "\n".join(lines)


def _compute_avg(task_results):
    """Compute average accuracy from task results dict."""
    if task_results is None:
        return 0.0
    vals = []
    for task in EVAL_TASKS:
        tr = find_task_result(task_results, task)
        v = extract_metric(tr)
        if v is not None:
            vals.append(v * 100 if v <= 1.0 else v)
    return sum(vals) / len(vals) if vals else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--calibs", nargs="+", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    data = load_results(args.results_dir, args.models, args.calibs)
    report = build_report(data, args.models, args.calibs)

    out_path = args.output or os.path.join(args.results_dir, "comparison.md")
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\nResults saved to: {out_path}")
    print(report)


if __name__ == "__main__":
    main()
