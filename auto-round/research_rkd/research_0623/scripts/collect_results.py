#!/usr/bin/env python3
"""Collect TLAS eval results into report.md tables."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
RES = ROOT / "results" / "qwen3.5_9b" / "bit4"
REPORT = ROOT / "report.md"

BASELINE_0617 = WORKSPACE / "research_rkd" / "research_0617" / "results" / "qwen3.5_9b" / "bit4"

STANDARD_TASKS = ["agieval", "mmlu", "gsm8k", "bbh", "truthfulqa_mc2", "arc_challenge", "mathqa"]
HARD_TASKS = ["ifeval", "humaneval_plus"]

MODELS = [
    ("FP", "fp", BASELINE_0617 / "eval.ablation_g1.json"),
    ("W4-MSE", "mse_pile", BASELINE_0617 / "eval.ablation_g1.json"),
    ("LALW+ALS base", "lalw_als_pile", BASELINE_0617 / "eval.ablation_g1.json"),
    ("CALS", "tlas_pile", RES / "eval.tlas_standard.json"),
]


def load_metrics(path: Path | None, model_key: str, tasks: list[str]) -> dict[str, float | None]:
    if path is None or not path.exists():
        return {t: None for t in tasks}
    data = json.loads(path.read_text())
    entry = data.get("results", data).get(model_key, {})
    metrics = entry.get("task_metrics", entry)
    out = {}
    for t in tasks:
        if t not in metrics:
            out[t] = None
            continue
        v = metrics[t]
        if isinstance(v, dict):
            out[t] = v.get("primary_score", v.get("acc"))
        else:
            out[t] = v
    return out


def fmt(v):
    return "—" if v is None else f"{v:.4f}"


def _has_rlas_scores(path: Path) -> bool:
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    metrics = data.get("results", {}).get("tlas_pile", {}).get("task_metrics", {})
    return bool(metrics)


def build_table(tasks: list[str], hard: bool = False) -> str:
    n_cols = len(tasks) + (2 if not hard else 1)  # 方法 + tasks [+ 均值]
    lines = ["| 方法 | " + " | ".join(tasks) + (" | 均值 |" if not hard else " |")]
    lines.append("|" + "---|" * n_cols)
    for label, key, src in MODELS:
        src_hard = BASELINE_0617 / "eval.ablation_hard_g3.json" if hard else src
        src_use = src_hard if hard else src
        if key == "tlas_pile":
            src_use = RES / ("eval.tlas_hard.json" if hard else "eval.tlas_standard.json")
        metrics = load_metrics(src_use, key, tasks)
        vals = [metrics[t] for t in tasks]
        row = [label] + [fmt(v) for v in vals]
        if not hard:
            valid = [v for v in vals if v is not None]
            mean = sum(valid) / len(valid) if valid else None
            row.append(fmt(mean))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    std_table = build_table(STANDARD_TASKS, hard=False)
    hard_table = build_table(HARD_TASKS, hard=True)

    verify_path = ROOT / "results" / "theory_verification.json"
    verify_status = "⏳"
    if verify_path.exists():
        v = json.loads(verify_path.read_text())
        verify_status = "✅ ALL PASS" if v.get("all_pass") else "❌ FAILED"

    text = REPORT.read_text() if REPORT.exists() else ""
    # Replace sections between markers
    def replace_section(content: str, marker: str, new_body: str) -> str:
        start = f"<!-- {marker}_START -->"
        end = f"<!-- {marker}_END -->"
        if start not in content:
            return content
        pre, rest = content.split(start, 1)
        _, post = rest.split(end, 1)
        return pre + start + "\n" + new_body + "\n" + end + post

    text = replace_section(text, "STD_TABLE", std_table)
    text = replace_section(text, "HARD_TABLE", hard_table)
    text = replace_section(
        text,
        "PROGRESS",
        f"| 瓶颈诊断 | ✅ |\n| CALS 量化 | {'✅' if (RES/'models'/'tlas_pile'/'model.safetensors.index.json').exists() else '🔄'} |\n| 标准 7 任务 | {'✅' if (RES/'eval.tlas_standard.json').exists() and _has_rlas_scores(RES/'eval.tlas_standard.json') else '🔄'} |\n| 困难 2 任务 | {'✅' if (RES/'eval.tlas_hard.json').exists() and _has_rlas_scores(RES/'eval.tlas_hard.json') else '🔄'} |",
    )
    REPORT.write_text(text)
    print(f"Updated {REPORT}")


if __name__ == "__main__":
    main()
