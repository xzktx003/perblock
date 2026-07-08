#!/usr/bin/env python
"""Collect partial/complete eval results from JSON files into report.md tables.

Reads eval.standard_g{1,2}.json + eval.hard_g{1,2}.json and rewrites
the result tables in report.md. Safe to run anytime - missing data shows '—'.

Usage:
    python scripts/collect_results.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "qwen3.5_9b" / "bit4"
REPORT = ROOT / "report.md"

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
HARD_TASKS = ["ifeval", "humaneval_plus"]
METHODS = ["fp", "mse", "loq", "lalw_als"]
CALIBS = ["pile", "arabic", "gsm8k"]


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def collect(*paths: Path) -> dict:
    """Merge results dicts from multiple eval json files."""
    out: dict = {}
    for p in paths:
        d = load_json(p)
        for name, body in d.get("results", {}).items():
            if name not in out:
                out[name] = body
                continue
            prev_tm = out[name].get("task_metrics", {})
            new_tm = body.get("task_metrics", {})
            merged_tm = dict(prev_tm)
            merged_tm.update(new_tm)
            out[name] = {**out[name], **body, "task_metrics": merged_tm}
    return out


def get_score(model: dict, task: str) -> str:
    tm = model.get("task_metrics", {})
    if task not in tm:
        return "—"
    score = tm[task].get("primary_score")
    if score is None:
        return "—"
    return f"{score:.4f}"


def get_mean(model: dict, tasks: list[str]) -> str:
    tm = model.get("task_metrics", {})
    scores = [tm[t]["primary_score"] for t in tasks if t in tm and tm[t].get("primary_score") is not None]
    if len(scores) != len(tasks):
        return "—"
    return f"{sum(scores) / len(scores):.4f}"


def get_gap(model: dict, fp: dict, tasks: list[str]) -> str:
    tm, fpm = model.get("task_metrics", {}), fp.get("task_metrics", {})
    if not all(t in tm and t in fpm for t in tasks):
        return "—"
    diffs = [tm[t]["primary_score"] - fpm[t]["primary_score"] for t in tasks]
    avg = sum(diffs) / len(diffs)
    return f"{avg:+.4f}"


def std_row(method: str, calib: str, results: dict) -> str:
    name = "fp" if method == "fp" else f"{method}_{calib}"
    label = {"fp": "FP", "mse": "W4-MSE", "loq": "LOQ", "lalw_als": "LALW+ALS"}[method]
    m = results.get(name, {})
    fp = results.get("fp", {})
    cells = [get_score(m, t) for t in STANDARD_TASKS]
    mean = get_mean(m, STANDARD_TASKS)
    gap = "—" if method == "fp" else get_gap(m, fp, STANDARD_TASKS)
    return f"| {label} | " + " | ".join(cells) + f" | {mean} | {gap} |"


def build_std_table(calib: str, results: dict) -> str:
    header = (
        "| 方法 | agieval | mmlu | gsm8k | bbh | truthfulqa | arc_c | mathqa | 均值 | Gap vs FP |\n"
        "|------|---------|------|-------|-----|------------|-------|--------|------|-----------|"
    )
    rows = [
        std_row("fp", calib, results),
        std_row("mse", calib, results),
        std_row("loq", calib, results),
        std_row("lalw_als", calib, results),
    ]
    return header + "\n" + "\n".join(rows)


def method_row(method: str, calib: str, results: dict) -> str:
    label = {"fp": "FP", "mse": "W4-MSE", "loq": "LOQ", "lalw_als": "LALW+ALS"}[method]
    name = "fp" if method == "fp" else f"{method}_{calib}"
    m = results.get(name, {})
    scores = [get_score(m, t) for t in HARD_TASKS]
    return f"| {label} | " + " | ".join(scores) + " |"


def build_hard_table(calib: str, results: dict) -> str:
    header = (
        "| 方法 | ifeval | humaneval_plus |\n"
        "|------|--------|----------------|"
    )
    rows = [
        method_row("fp", calib, results),
        method_row("mse", calib, results),
        method_row("loq", calib, results),
        method_row("lalw_als", calib, results),
    ]
    return header + "\n" + "\n".join(rows)


def replace_section(text: str, header: str, new_table: str) -> str:
    pat = re.compile(rf"({re.escape(header)}\n\n)\|.*?(?=\n\n|\n###|\n---|\Z)", re.DOTALL)
    return pat.sub(lambda m: m.group(1) + new_table, text)


def main() -> None:
    std_results = collect(RES / "eval.standard_g1.json", RES / "eval.standard_g2.json")
    hard_results = collect(
        RES / "eval.hard_g1.json",
        RES / "eval.hard_g2.json",
    )

    text = REPORT.read_text()

    text = replace_section(text, "### 3.1 Pile-10k 校准（域内）", build_std_table("pile", std_results))
    text = replace_section(text, "### 3.2 Arabic 校准（跨语言偏移）", build_std_table("arabic", std_results))
    text = replace_section(text, "### 3.3 GSM8K 校准（跨域偏移）", build_std_table("gsm8k", std_results))

    text = replace_section(text, "### 4.1 Pile-10k 校准（域内）", build_hard_table("pile", hard_results))
    text = replace_section(text, "### 4.2 Arabic 校准（跨语言偏移）", build_hard_table("arabic", hard_results))
    text = replace_section(text, "### 4.3 GSM8K 校准（跨域偏移）", build_hard_table("gsm8k", hard_results))

    REPORT.write_text(text)

    std_done = {n: len(b.get("task_metrics", {})) for n, b in std_results.items()}
    hard_done = {
        n: sum(1 for t in HARD_TASKS if t in b.get("task_metrics", {}))
        for n, b in hard_results.items()
    }
    print("Standard models (tasks done / 7):")
    for n, c in sorted(std_done.items()):
        print(f"  {n}: {c}/7")
    print("Hard models (tasks done / 2):")
    for n, c in sorted(hard_done.items()):
        print(f"  {n}: {c}/2")
    print(f"\nReport refreshed: {REPORT}")


if __name__ == "__main__":
    main()
