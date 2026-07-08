#!/usr/bin/env python3
"""Generate comprehensive per-model comparison tables and final report."""
import json
import glob
import os
import sys
from collections import defaultdict

TASKS = ["arc_challenge", "gpqa_diamond_0_shot", "hellaswag", "mathqa", "medmcqa", "mmlu", "piqa"]
TASK_SHORT = {
    "arc_challenge": "ARC-C",
    "gpqa_diamond_0_shot": "GPQA",
    "hellaswag": "HellaSwag",
    "mathqa": "MathQA",
    "medmcqa": "MedMCQA",
    "mmlu": "MMLU",
    "piqa": "PIQA",
}

MODELS = {
    "qwen3_06b": {"name": "Qwen3-0.6B", "has_gptq": True},
    "qwen3_4b":  {"name": "Qwen3-4B-Instruct-2507", "has_gptq": True},
    "qwen3_8b":  {"name": "Qwen3-8B", "has_gptq": True},
    "qwen3_5_9b": {"name": "Qwen3.5-9B", "has_gptq": False},
}


def load_results(base_dir, prefix, calib_name):
    """Load eval_results.json and return dict of {model_name: {task: score, 'mean': mean}}"""
    path = os.path.join(base_dir, f"{prefix}_{calib_name}", "eval_results.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    out = {}
    for name, info in data["results"].items():
        tasks = info["task_metrics"]
        scores = {t: tasks[t]["primary_score"] for t in TASKS if t in tasks}
        scores["mean"] = info["overall_mean"]
        out[name] = scores
    return out


def collect_all(base_2406, base_2407, prefix):
    """Collect all calib methods for a model prefix."""
    results = {}

    # FP16 baseline
    fp16 = load_results(base_2406, prefix, "fp16")
    if fp16:
        results["FP16"] = list(fp16.values())[0]

    # Single-domain calibrations from 2406
    for calib in ["existing_mix4", "gpqa", "gsm8k", "humaneval", "mmlu", "random_gen",
                   "selfgen_gep", "selfgen_gep_filtered", "wikitext2"]:
        data = load_results(base_2406, prefix, calib)
        for name, scores in data.items():
            # Determine quantizer
            if "autoround" in name or name.endswith("_ar"):
                label = f"{calib} (AR)"
            elif "gptq" in name:
                label = f"{calib} (GPTQ)"
            else:
                label = f"{calib} ({name.split('_')[-1]})"
            results[label] = scores

    # MMGDC from 2407
    mmgdc = load_results(base_2407, prefix, f"mmgdc")
    for name, scores in mmgdc.items():
        if "autoround" in name:
            results["MMGDC (AR)"] = scores
        elif "gptq" in name:
            results["MMGDC (GPTQ)"] = scores

    # ACS from 2407
    acs = load_results(base_2407, prefix, f"acs")
    for name, scores in acs.items():
        if "autoround" in name:
            results["ACS (AR)"] = scores
        elif "gptq" in name:
            results["ACS (GPTQ)"] = scores

    return results


def make_table(model_name, results, quantizer_filter=None):
    """Generate a markdown table for one model.
    quantizer_filter: None=all, 'AR'=autoround only, 'GPTQ'=gptq only
    """
    # Filter by quantizer if specified
    if quantizer_filter:
        filtered = {}
        for k, v in results.items():
            if k == "FP16" or f"({quantizer_filter})" in k:
                filtered[k] = v
        results = filtered

    if not results:
        return ""

    lines = []
    lines.append(f"### {model_name}" + (f" — {quantizer_filter}" if quantizer_filter else ""))
    lines.append("")

    # Header
    header = "| Calibration Method |"
    for t in TASKS:
        header += f" {TASK_SHORT[t]} |"
    header += " **Mean** |"
    lines.append(header)

    sep = "|:---|"
    for _ in TASKS:
        sep += ":---:|"
    sep += ":---:|"
    lines.append(sep)

    # Find best per task (excluding FP16)
    best_per_task = {}
    for t in TASKS + ["mean"]:
        vals = []
        for k, v in results.items():
            if k == "FP16":
                continue
            if t in v:
                vals.append(v[t])
        if vals:
            best_per_task[t] = max(vals)

    # Rows sorted by mean descending
    sorted_methods = sorted(results.items(), key=lambda x: x[1].get("mean", 0), reverse=True)

    for method, scores in sorted_methods:
        row = f"| {method} |"
        for t in TASKS:
            val = scores.get(t, None)
            if val is None:
                row += " - |"
            else:
                formatted = f"{val:.4f}"
                if method != "FP16" and t in best_per_task and val >= best_per_task[t] - 1e-6:
                    formatted = f"**{formatted}**"
                row += f" {formatted} |"
        mean_val = scores.get("mean", 0)
        formatted_mean = f"{mean_val:.4f}"
        if method != "FP16" and "mean" in best_per_task and mean_val >= best_per_task["mean"] - 1e-6:
            formatted_mean = f"**{formatted_mean}**"
        row += f" {formatted_mean} |"
        lines.append(row)

    lines.append("")
    return "\n".join(lines)


def make_summary_table(all_results):
    """Generate a cross-model summary table showing best method per model."""
    lines = []
    lines.append("## Summary: Best Calibration Method per Model")
    lines.append("")
    lines.append("| Model | Best AR Method | AR Mean | Best GPTQ Method | GPTQ Mean |")
    lines.append("|:---|:---|:---:|:---|:---:|")

    for prefix, info in MODELS.items():
        results = all_results[prefix]
        # Best AR
        best_ar = None
        best_ar_mean = -1
        best_gptq = None
        best_gptq_mean = -1
        for method, scores in results.items():
            if method == "FP16":
                continue
            mean = scores.get("mean", 0)
            if "(AR)" in method and mean > best_ar_mean:
                best_ar = method
                best_ar_mean = mean
            if "(GPTQ)" in method and mean > best_gptq_mean:
                best_gptq = method
                best_gptq_mean = mean

        ar_str = f"{best_ar} | {best_ar_mean:.4f}" if best_ar else "- | -"
        gptq_str = f"{best_gptq} | {best_gptq_mean:.4f}" if best_gptq else "- | -"
        lines.append(f"| {info['name']} | {ar_str} | {gptq_str} |")

    lines.append("")
    return "\n".join(lines)


def main():
    base_2406 = "research/research-20260406/results"
    base_2407 = "research/research-20260407/results"

    all_results = {}
    report_parts = []

    report_parts.append("# ACS Calibration Method — Comprehensive Evaluation Report")
    report_parts.append("")
    report_parts.append("## Experiment Setup")
    report_parts.append("")
    report_parts.append("- **Quantization**: W4A16 (4-bit weights, 16-bit activations)")
    report_parts.append("- **AutoRound**: 200 iterations, batch size 8, sequence length 512, 128 samples")
    report_parts.append("- **GPTQ**: 4-bit, group size 128")
    report_parts.append("- **Evaluation**: 7 tasks × 200 samples each (ARC-C, GPQA, HellaSwag, MathQA, MedMCQA, MMLU, PIQA)")
    report_parts.append("- **Calibration Methods**: Single-domain (gpqa, gsm8k, humaneval, mmlu, wikitext2), mixed (existing_mix4), generated (selfgen_gep, random_gen), MMGDC, ACS (ours)")
    report_parts.append("")

    for prefix, info in MODELS.items():
        results = collect_all(base_2406, base_2407, prefix)
        all_results[prefix] = results

        report_parts.append(f"## {info['name']}")
        report_parts.append("")

        # AR table
        report_parts.append(make_table(info["name"], results, "AR"))

        # GPTQ table (if applicable)
        if info["has_gptq"]:
            report_parts.append(make_table(info["name"], results, "GPTQ"))

    # Summary
    report_parts.append(make_summary_table(all_results))

    # ACS ranking analysis
    report_parts.append("## ACS Per-Model Ranking")
    report_parts.append("")
    for prefix, info in MODELS.items():
        results = all_results[prefix]
        # Rank for AR
        ar_methods = {k: v["mean"] for k, v in results.items() if "(AR)" in k}
        if ar_methods:
            ranked = sorted(ar_methods.items(), key=lambda x: x[1], reverse=True)
            acs_rank = next((i+1 for i, (m, _) in enumerate(ranked) if "ACS" in m), "N/A")
            report_parts.append(f"- **{info['name']}** AR: ACS rank = **{acs_rank}** / {len(ranked)} (mean = {ar_methods.get('ACS (AR)', 0):.4f})")
        # Rank for GPTQ
        gptq_methods = {k: v["mean"] for k, v in results.items() if "(GPTQ)" in k}
        if gptq_methods:
            ranked = sorted(gptq_methods.items(), key=lambda x: x[1], reverse=True)
            acs_rank = next((i+1 for i, (m, _) in enumerate(ranked) if "ACS" in m), "N/A")
            report_parts.append(f"- **{info['name']}** GPTQ: ACS rank = **{acs_rank}** / {len(ranked)} (mean = {gptq_methods.get('ACS (GPTQ)', 0):.4f})")

    report_parts.append("")

    report = "\n".join(report_parts)
    out_path = "research/research-20260407/REPORT_ACS.md"
    with open(out_path, "w") as f:
        f.write(report)
    print(f"Report written to {out_path}")
    print(report)


if __name__ == "__main__":
    main()
