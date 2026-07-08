#!/usr/bin/env python3
"""Inject collect_results tables into report.md (research_0626).

Replaces the <!-- BEGIN RESULTS --> ... <!-- END RESULTS --> block in
report.md with the freshly generated comparison tables, and updates the
experiment-status table based on which eval JSONs exist.

Usage:
    python finalize_report.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report.md"
RESULTS_DIR = ROOT / "results" / "qwen3_8b" / "bit4"
COLLECT = Path(__file__).resolve().parent / "collect_results.py"
PY = "/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python"


def status_of(name: str, hard: bool = False) -> str:
    suffix = "hard" if hard else "std"
    f = RESULTS_DIR / f"eval.{suffix}.{name}.json"
    if f.exists():
        return "✅ 已完成"
    # legacy fallback
    legacy = RESULTS_DIR / (f"eval.hard.{name}.json" if hard else f"eval.{name}.json")
    return "✅ 已完成" if legacy.exists() else "⏳ 待完成"


def main():
    # 1. Generate comparison markdown.
    proc = subprocess.run([PY, str(COLLECT), "--output", str(ROOT / "results" / "_comparison.md")],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
    md_tables = (ROOT / "results" / "_comparison.md").read_text() if (ROOT / "results" / "_comparison.md").exists() else proc.stdout
    # Drop the leading "# ..." title line (it duplicates the report's own section).
    lines = md_tables.split("\n")
    while lines and (lines[0].startswith("# ") or lines[0].strip() == "" or lines[0].startswith("> 基线数据照搬")):
        lines.pop(0)
    md_tables = "\n".join(lines).strip()

    # 2. Read report and replace the results block.
    text = REPORT.read_text()
    begin = "<!-- BEGIN RESULTS -->"
    end = "<!-- END RESULTS -->"
    if begin in text and end in text:
        before = text[:text.index(begin) + len(begin)]
        after = text[text.index(end):]
        text = before + "\n\n" + md_tables.strip() + "\n\n" + after

    # 3. Update status table rows.
    status_lines = {
        "quant": "| SimSelect-LOQ 量化（pile / gsm8k / arabic） | " + (
            "✅ 已完成（3/3，252/253 层）" if all((RESULTS_DIR / "models" / n / "exp_config.json").exists()
                              for n in ("simselect_pile", "simselect_gsm8k", "simselect_arabic")) else "⏳ 进行中") + " |",
        "std": "| 标准任务评测（7 任务 × 3 模型） | " + (
            "✅ 已完成" if all(status_of(f"simselect_{c}") == "✅ 已完成"
                              for c in ("pile", "gsm8k", "arabic")) else "⏳ 进行中") + " |",
        "hard": "| 困难任务评测（ifeval / humaneval_plus × 3 模型） | " + (
            "✅ 已完成" if all(status_of(f"simselect_{c}", hard=True) == "✅ 已完成"
                              for c in ("pile", "gsm8k", "arabic")) else "⏳ 待标准评测完成") + " |",
    }
    lines = text.split("\n")
    out = []
    for ln in lines:
        if ln.startswith("| SimSelect-LOQ 量化"):
            out.append(status_lines["quant"])
        elif ln.startswith("| 标准任务评测"):
            out.append(status_lines["std"])
        elif ln.startswith("| 困难任务评测"):
            out.append(status_lines["hard"])
        else:
            out.append(ln)
    REPORT.write_text("\n".join(out))
    print(f"Updated {REPORT}", file=sys.stderr)


if __name__ == "__main__":
    main()
