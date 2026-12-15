#!/usr/bin/env python3
"""Audit whether every scheduled SPCR gap condition has an auditable outcome."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any


EXPECTED = (
    "q8_mech_nosuffix", "q8_mech_anchorprox", "q8_mech_suffix05", "q8_mech_suffix2",
    "q8_budget_b1", "q8_budget_b2", "q8_budget_b3", "q8_budget_b4",
    "q14_mech_nosuffix", "q14_mech_anchorprox", "q14_mech_suffix05", "q14_mech_suffix2",
    "q14_budget_b1", "q14_budget_b2", "q14_budget_b3", "q14_budget_b4",
    "q8_strict_crossfit", "q14_strict_crossfit",
    "llama_budget_b2", "llama_mech_nosuffix", "llama_mech_suffix2",
    "q4_legacy_spcr",
)


def load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def find_summary(run_dir: Path) -> dict[str, Any] | None:
    root_summary = run_dir / "result_summary.json"
    if root_summary.is_file():
        return load(root_summary)
    paths = sorted(run_dir.glob("exact/*/result_summary.json"))
    return load(paths[0]) if paths else None


def audit_condition(root: Path, label: str) -> dict[str, Any]:
    run_dir = root / f"run_{label}"
    quality_dir = root / f"quality_{label}"
    freeze = load(run_dir / "frozen" / "freeze_manifest.json")
    summary = find_summary(run_dir)
    quality = load(quality_dir / "result_summary.json")
    errors: list[str] = []
    if freeze is None:
        errors.append("missing_freeze_manifest")
    if summary is None:
        errors.append("missing_runner_summary")
    if quality is None:
        marker = root / f"quality_{label}.quality_failed"
        errors.append("quality_failed" if marker.exists() else "missing_quality_summary")

    if freeze is not None:
        if freeze.get("selection_frozen_before_quality") is not True:
            errors.append("selection_not_frozen_before_quality")
        if freeze.get("heldout_or_test_read") is True:
            errors.append("heldout_or_test_read_during_selection")
    if summary is not None:
        # Current runner summaries expose the same invariant as
        # ``selection_frozen_before_quality``; older summaries used the more
        # explicit ``accepted_set_frozen`` spelling.
        # A no-certificate runner outcome is a valid negative result when the
        # downstream quality wrapper records ``no_positive_candidate``: there
        # is no deployable accepted set to freeze, but the selection protocol
        # was still closed before quality was opened.
        negative_terminal = (
            summary.get("status") == "no_certificate_stop"
            and quality is not None
            and quality.get("status") == "no_positive_candidate"
        )
        if not negative_terminal and not summary.get(
            "accepted_set_frozen", summary.get("selection_frozen_before_quality", False)
        ):
            errors.append("accepted_set_not_frozen")
        if summary.get("quality_metrics_read", False):
            errors.append("quality_read_during_runner")
    quality_status = None if quality is None else quality.get("status")
    terminal_quality = quality_status in {
        "complete", "no_positive_candidate", "stopped_after_cirs_rejection"
    }
    if quality is not None and quality_status == "complete":
        for key in ("wikitext2_ppl", "c4_ppl_128x2048", "six_task_macro", "effective_average_bits"):
            if quality.get(key) is None:
                errors.append(f"missing_quality_{key}")
        if quality.get("quality_metrics_used_for_selection") is not False:
            errors.append("quality_used_for_selection")
    if not terminal_quality and quality is not None:
        errors.append(f"nonterminal_quality_status:{quality_status}")

    return {
        "condition": label,
        "runner_status": "complete" if summary is not None else "missing",
        "quality_status": quality_status,
        "accepted_blocks": [] if summary is None else summary.get("accepted_blocks", []),
        "selection_frozen_before_quality": None if freeze is None else freeze.get("selection_frozen_before_quality"),
        "packed_average_bits": None if quality is None else quality.get("effective_average_bits"),
        "errors": errors,
        "terminal": not errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    rows = [audit_condition(root, label) for label in EXPECTED]
    missing = [row["condition"] for row in rows if row["runner_status"] == "missing"]
    nonterminal = [row["condition"] for row in rows if row["quality_status"] not in {"complete", "no_positive_candidate", "stopped_after_cirs_rejection"}]
    failed = [row["condition"] for row in rows if row["errors"]]
    payload = {
        "root": str(root),
        "created_at": datetime.now().astimezone().isoformat(),
        "expected_conditions": list(EXPECTED),
        "completed_terminal_conditions": sum(row["terminal"] for row in rows),
        "missing_conditions": missing,
        "nonterminal_conditions": nonterminal,
        "failed_audit_conditions": failed,
        "rows": rows,
    }
    output = root / "matrix_audit.json"
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [
        f"# SPCR ICML 缺口矩阵审计（{payload['created_at']}）",
        "",
        f"- 预注册条件：{len(EXPECTED)}",
        f"- 已完成且通过审计：{payload['completed_terminal_conditions']}",
        f"- 缺失：{len(missing)}",
        f"- 非终态：{len(nonterminal)}",
        f"- 审计失败：{len(failed)}",
        "",
        "| 条件 | runner | quality | 接受块 | packed bits | 审计错误 |",
        "|---|---|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition']} | {row['runner_status']} | {row['quality_status'] or 'missing'} | {row['accepted_blocks']} | {row['packed_average_bits'] if row['packed_average_bits'] is not None else 'NA'} | {', '.join(row['errors']) or 'none'} |"
        )
    report = root / "matrix_audit.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"audit": str(output), "report": str(report), "terminal": payload["completed_terminal_conditions"], "expected": len(EXPECTED)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
