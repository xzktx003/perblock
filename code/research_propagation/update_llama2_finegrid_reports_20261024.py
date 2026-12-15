#!/usr/bin/env python3
"""Replace completed Llama2 fine-grid report placeholders with measured results."""

from __future__ import annotations

import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = (
    PROJECT_ROOT
    / "code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
)
RUN_STAMP = "20261024-175954"
WAVES = (
    (44, "0p4109375", "0p6875"),
    (45, "0p4140625", "0p6875"),
    (46, "0p4125", "0p6859375"),
    (47, "0p4125", "0p6890625"),
    (48, "0p4109375", "0p6859375"),
    (49, "0p4140625", "0p6890625"),
    (50, "0p4109375", "0p6890625"),
    (51, "0p4140625", "0p6859375"),
)
TASK_NAMES = {
    "arc_challenge": "ARC-C",
    "arc_easy": "ARC-E",
    "hellaswag": "HellaSwag",
    "lambada_openai": "LAMBADA",
    "piqa": "PIQA",
    "boolq": "BoolQ",
    "mmlu": "MMLU",
    "winogrande": "WinoGrande",
}


def read_key_values(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key] = value
    return values


def task_rows(payload: dict) -> list[str]:
    metrics = payload.get("task_metrics", {})
    rows = []
    for key, label in TASK_NAMES.items():
        if key not in metrics:
            continue
        score = float(metrics[key]["primary_score"])
        rows.append(f"| {label} | {100 * score:.4f}% |")
    return rows


def result_section(
    wave: int,
    result_dir: Path,
    summary: dict,
    eight_task_payload: dict,
    six_task_payload: dict,
    completed: dict[str, str],
    config: dict[str, str],
) -> str:
    accepted = summary.get("accepted_blocks", [])
    quality_status = summary.get("status", "unknown")
    screen_path = result_dir / "run" / "exact" / result_dir.name / "result_summary.json"
    screen = json.loads(screen_path.read_text(encoding="utf-8")) if screen_path.exists() else {}
    metrics = [
        ("WikiText-2 test PPL↓", summary.get("wikitext2_ppl"), ""),
        ("C4 validation PPL (128×2048)↓", summary.get("c4_ppl_128x2048"), ""),
        ("六项准确率宏平均↑", summary.get("six_task_macro"), "%"),
        ("八项准确率宏平均↑", summary.get("table_main_macro_accuracy"), "%"),
        ("实测平均位宽", summary.get("effective_average_bits"), " bit"),
    ]
    rows = []
    for label, value, suffix in metrics:
        shown = "—" if value is None else (
            f"{100 * float(value):.4f}%" if suffix == "%" else f"{float(value):.6f}{suffix}"
        )
        rows.append(f"| {label} | {shown} |")
    rows.extend(
        [
            f"| CIRS接受块 | {accepted} |",
            f"| 精确阶段选中块 | {screen.get('exact_selected_blocks', [])} |",
            f"| GPU | {config.get('gpu', '—')} |",
            f"| 总耗时 | {completed.get('total_wall_seconds', '—')} 秒 |",
            f"| 完成时间 | {completed.get('completed_at', '—')} |",
        ]
    )
    section = [
        "## 实验结果",
        "",
        f"wave{wave} 质量状态为 `{quality_status}`。六项准确率采用 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；八项主表准确率另含 BoolQ 与 MMLU。",
        "",
        "| 汇总指标 | 结果 |",
        "|---|---:|",
        *rows,
        "",
        "### 八项任务准确率",
        "",
        "| 任务 | 准确率 |",
        "|---|---:|",
        *task_rows(eight_task_payload),
        "",
        "### 六项任务准确率",
        "",
        "| 任务 | 准确率 |",
        "|---|---:|",
        *task_rows(six_task_payload),
    ]
    return "\n".join(section)


def update_wave(wave: int, beta: str, gamma: str) -> bool:
    label = f"llama2_7b_spcr_e13_beta{beta}_gamma{gamma}_wave{wave}_fine_{RUN_STAMP}"
    result_dir = RESULTS_ROOT / label
    completed_path = result_dir / "COMPLETED.txt"
    summary_path = result_dir / "quality" / "result_summary.json"
    eight_path = result_dir / "quality" / "llama8_tasks_full.json"
    six_path = result_dir / "quality" / "quality" / "final" / "six_tasks_full.json"
    if not all(path.is_file() for path in (completed_path, summary_path, eight_path, six_path)):
        return False

    completed = read_key_values(completed_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    eight_task_payload = json.loads(eight_path.read_text(encoding="utf-8"))
    six_task_payload = json.loads(six_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        return False
    if eight_task_payload.get("complete") is not True or six_task_payload.get("complete") is not True:
        return False

    report = PROJECT_ROOT / "report" / f"spcr_llama2_7b_e13_finegrid_wave{wave}_{RUN_STAMP}.md"
    if not report.is_file():
        raise FileNotFoundError(f"expected experiment report: {report}")
    text = report.read_text(encoding="utf-8")
    config = read_key_values(result_dir / "config.txt")
    updated_section = result_section(
        wave, result_dir, summary, eight_task_payload, six_task_payload, completed, config
    )
    pattern = re.compile(r"(?ms)^## 实验结果\s*\n.*?(?=^## |\Z)")
    if not pattern.search(text):
        raise ValueError(f"missing result section in {report}")
    report.write_text(pattern.sub(updated_section + "\n\n", text, count=1), encoding="utf-8")
    print(f"updated wave{wave}: {report}")
    return True


def main() -> None:
    updated = 0
    for wave, beta, gamma in WAVES:
        updated += update_wave(wave, beta, gamma)
    print(f"updated_reports={updated}")


if __name__ == "__main__":
    main()
