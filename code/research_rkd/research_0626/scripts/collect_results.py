#!/usr/bin/env python3
"""Collect SimSelect-LOQ results vs hardcoded 0612 baselines (research_0626).

Baselines (W4-MSE / LOQ / LALW+ALS) are taken directly from
research_0612/report.md (the user instructed to reuse those numbers without
re-evaluating).  Only SimSelect-LOQ results are read from freshly generated
eval JSONs:

  * results/qwen3_8b/bit4/eval.simselect_{pile,arabic,gsm8k}.json         (7 tasks)
  * results/qwen3_8b/bit4/eval.hard.simselect_{pile,arabic,gsm8k}.json    (hard tasks)

Emits a Markdown comparison to stdout and a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

R0626 = Path(__file__).resolve().parents[1] / "results" / "qwen3_8b" / "bit4"

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
HARD_TASKS = ["ifeval", "humaneval_plus"]

# ---- Baselines from research_0612/report.md (照搬，不重测) ----
FP_STANDARD = {
    "agieval": 0.5693, "mmlu": 0.7290, "gsm8k": 0.8825, "bbh": 0.7963,
    "truthfulqa_mc2": 0.5442, "arc_challenge": 0.5648, "mathqa": 0.4948,
}
FP_HARD = {"ifeval": 0.2311, "humaneval_plus": 0.5976}

# 7 standard tasks, per calib set.  Source: research_0612/report.md §4
BASELINES_STANDARD = {
    "pile": {
        "W4-MSE":     [0.5501, 0.7215, 0.8757, 0.7853, 0.5402, 0.5580, 0.4891],
        "LOQ":        [0.5521, 0.7213, 0.8757, 0.7767, 0.5395, 0.5520, 0.4670],
        "LALW+ALS":   [0.5512, 0.7198, 0.8795, 0.7795, 0.5388, 0.5648, 0.4891],
    },
    "arabic": {
        "W4-MSE":     [0.5450, 0.7180, 0.8810, 0.7692, 0.5435, 0.5418, 0.4700],
        "LOQ":        [0.5489, 0.7166, 0.8704, 0.7564, 0.5364, 0.5452, 0.4616],
        "LALW+ALS":   [0.5472, 0.7160, 0.8870, 0.7784, 0.5465, 0.5580, 0.4817],
    },
    "gsm8k": {
        "W4-MSE":     [0.5514, 0.7159, 0.8810, 0.7882, 0.5353, 0.5657, 0.4727],
        "LOQ":        [0.5502, 0.7173, 0.8817, 0.7785, 0.5480, 0.5776, 0.4824],
        "LALW+ALS":   [0.5461, 0.7162, 0.8817, 0.7851, 0.5433, 0.5614, 0.4921],
    },
}

# Hard tasks (ifeval, humaneval_plus), per calib set.  Source: research_0612/report.md §7.4
BASELINES_HARD = {
    "pile": {
        "W4-MSE":     {"ifeval": 0.1941, "humaneval_plus": 0.5122},
        "LOQ":        {"ifeval": 0.2107, "humaneval_plus": 0.6159},
        "LALW+ALS":   {"ifeval": 0.1922, "humaneval_plus": 0.6037},
    },
    "arabic": {
        "W4-MSE":     {"ifeval": 0.2495, "humaneval_plus": 0.5305},
        "LOQ":        {"ifeval": 0.2403, "humaneval_plus": 0.6220},
        "LALW+ALS":   {"ifeval": 0.2348, "humaneval_plus": 0.6220},
    },
    "gsm8k": {
        "W4-MSE":     {"ifeval": 0.1922, "humaneval_plus": 0.5549},
        "LOQ":        {"ifeval": 0.2218, "humaneval_plus": 0.5915},
        "LALW+ALS":   {"ifeval": 0.1922, "humaneval_plus": 0.6159},
    },
}


def _extract_scores(eval_json: Path) -> dict[str, float]:
    if not eval_json.exists():
        return {}
    data = json.loads(eval_json.read_text())
    results = data.get("results", {})
    if not results:
        return {}
    entry = next(iter(results.values()))
    tm = entry.get("task_metrics", {})
    return {t: tm[t]["primary_score"] for t in tm if "primary_score" in tm[t]}


def load_simselect_standard(calib: str) -> dict[str, float]:
    # Prefer the new GPU7 sequential eval files (eval.std.*), fall back to legacy names.
    for fname in (f"eval.std.simselect_{calib}.json", f"eval.simselect_{calib}.json"):
        p = R0626 / fname
        if p.exists():
            return _extract_scores(p)
    return {}


def load_simselect_hard(calib: str) -> dict[str, float]:
    for fname in (f"eval.hard.simselect_{calib}.json", f"eval.hard.simselect_{calib}.json"):
        p = R0626 / fname
        if p.exists():
            return _extract_scores(p)
    return {}


def gap_str(score, fp) -> str:
    if score is None:
        return "—"
    g = (fp - score) / fp * 100
    return f"+{g:.2f}%" if g >= 0 else f"{g:.2f}%"


def build_standard_table(calib: str) -> str:
    fp = FP_STANDARD
    ss = load_simselect_standard(calib)
    methods = ["W4-MSE", "LOQ", "LALW+ALS", "SimSelect-LOQ"]
    rows = []
    header = "| 方法 | " + " | ".join(STANDARD_TASKS) + " | 均值 | Gap vs FP |"
    sep = "|" + "---|" * (len(STANDARD_TASKS) + 3)
    rows.append(header)
    rows.append(sep)
    fp_mean = sum(fp.values()) / len(fp)
    rows.append("| FP | " + " | ".join(f"{fp[t]:.4f}" for t in STANDARD_TASKS) + f" | {fp_mean:.4f} | — |")
    for m in methods:
        if m == "SimSelect-LOQ":
            s = ss
            vals = [s.get(t) for t in STANDARD_TASKS]
        else:
            vals = BASELINES_STANDARD[calib][m]
            s = dict(zip(STANDARD_TASKS, vals))
        present = [v for v in vals if v is not None]
        mean = sum(present) / len(present) if present else None
        n_done = len(present)
        n_total = len(STANDARD_TASKS)
        gap = gap_str(mean, fp_mean) if mean is not None else "—"
        cells = [f"{v:.4f}" if v is not None else "—" for v in vals]
        if mean is not None:
            mean_cell = f"{mean:.4f}" if n_done == n_total else f"{mean:.4f} ({n_done}/{n_total})"
            # Gap only meaningful when all tasks present; otherwise mark partial.
            gap = gap if n_done == n_total else f"({n_done}/{n_total})"
        else:
            mean_cell = "—"
            gap = "—"
        rows.append(f"| {m} | " + " | ".join(cells) + f" | {mean_cell} | {gap} |")
    return f"### {calib.capitalize()} 校准（7 标准任务）\n\n" + "\n".join(rows) + "\n"


def build_hard_table(calib: str) -> str:
    fp = FP_HARD
    ss = load_simselect_hard(calib)
    methods = ["W4-MSE", "LOQ", "LALW+ALS", "SimSelect-LOQ"]
    rows = []
    header = "| 方法 | ifeval | humaneval_plus | Gap(if) | Gap(he) |"
    sep = "|---|---|---|---|---|"
    rows.append(header)
    rows.append(sep)
    rows.append(f"| FP | {fp['ifeval']:.4f} | {fp['humaneval_plus']:.4f} | — | — |")
    for m in methods:
        if m == "SimSelect-LOQ":
            s = ss
        else:
            s = BASELINES_HARD[calib][m]
        ife = s.get("ifeval")
        he = s.get("humaneval_plus")
        ife_cell = f"{ife:.4f}" if ife is not None else "—"
        he_cell = f"{he:.4f}" if he is not None else "—"
        rows.append(f"| {m} | {ife_cell} | {he_cell} | {gap_str(ife, fp['ifeval'])} | {gap_str(he, fp['humaneval_plus'])} |")
    return f"### {calib.capitalize()} 校准（困难任务）\n\n" + "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    sections = ["# SimSelect-LOQ 对比汇总（research_0626）\n",
                "> 基线数据照搬 research_0612/report.md；SimSelect-LOQ 为本轮新测。\n"]
    for calib in ["pile", "arabic", "gsm8k"]:
        sections.append(build_standard_table(calib))
    sections.append("\n---\n## 困难任务对比\n")
    for calib in ["pile", "arabic", "gsm8k"]:
        sections.append(build_hard_table(calib))

    md = "\n".join(sections)
    if args.output:
        Path(args.output).write_text(md)
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(md)

    summary = {"fp_standard": FP_STANDARD, "fp_hard": FP_HARD,
               "baselines_standard": BASELINES_STANDARD, "baselines_hard": BASELINES_HARD}
    for calib in ["pile", "arabic", "gsm8k"]:
        summary["simselect_" + calib] = {
            "standard": load_simselect_standard(calib),
            "hard": load_simselect_hard(calib),
        }
    out_json = Path(__file__).resolve().parents[1] / "results" / "comparison_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(f"[summary] -> {out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
