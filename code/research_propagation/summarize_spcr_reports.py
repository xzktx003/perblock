#!/usr/bin/env python3
"""Build a CPU-only SPCR result summary report from frozen run artifacts.

The script intentionally reads only JSON files already produced by runners:

* ``result_summary.json``
* ``quality/wikitext2_ppl_full.json``
* ``quality/c4_ppl_full.json``
* ``quality/six_tasks_full.json``
* ``quality/effective_bitwidth.json``

It does not import torch, load models, call lm_eval, or touch any runner state.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_ORDER = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)
TASK_LABELS = {
    "arc_challenge": "ARC-C",
    "arc_easy": "ARC-E",
    "hellaswag": "HellaSwag",
    "lambada_openai": "LAMBADA",
    "piqa": "PIQA",
    "winogrande": "WinoGrande",
}


@dataclass(frozen=True)
class AnchorMetrics:
    wikitext2_ppl: float | None = None
    c4_ppl: float | None = None
    six_task_macro: float | None = None
    packed_avg_bits: float | None = None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def _fmt_percent_delta(candidate: float | None, anchor: float | None, lower_is_better: bool) -> str:
    if candidate is None or anchor in (None, 0):
        return "NA"
    delta = candidate - anchor
    if lower_is_better:
        rel = -delta / anchor * 100.0
        sign = "+" if rel >= 0 else ""
        return f"{sign}{rel:.2f}%"
    rel = delta * 100.0
    sign = "+" if rel >= 0 else ""
    return f"{sign}{rel:.3f} pp"


def _task_score(task_payload: dict[str, Any]) -> float:
    if "primary_score" in task_payload:
        return float(task_payload["primary_score"])
    raw = task_payload.get("raw", {})
    for metric in ("acc_norm,none", "acc,none"):
        if metric in raw:
            return float(raw[metric])
    raise ValueError(f"cannot find primary score in task payload keys={sorted(task_payload)}")


def _six_task_scores(payload: dict[str, Any]) -> dict[str, float]:
    metrics = payload.get("task_metrics", {})
    scores: dict[str, float] = {}
    for task in payload.get("tasks", DEFAULT_TASK_ORDER):
        if task not in metrics:
            continue
        scores[task] = _task_score(metrics[task])
    if not scores:
        raise ValueError("six_tasks_full.json contains no usable task metrics")
    return scores


def _infer_model_label(run_dir: Path, bitwidth: dict[str, Any], six: dict[str, Any]) -> str:
    reference = str(bitwidth.get("reference_model") or "")
    model_key = str(six.get("model_key") or "")
    combined = f"{reference} {model_key} {run_dir.name}".lower()
    if "qwen3_14b" in combined or "qwen3-14b" in combined:
        return "Qwen3-14B"
    if "qwen3_8b" in combined or "qwen3-8b" in combined:
        return "Qwen3-8B"
    if "llama31_8b" in combined or "llama-3.1-8b" in combined or "llama3.1-8b" in combined:
        return "Llama-3.1-8B"
    if reference:
        return Path(reference).name
    return run_dir.name


def _infer_budget_label(summary: dict[str, Any]) -> str:
    fixed = "fixed" if summary.get("fixed_budget") else "variable"
    blocks = summary.get("materialized_blocks") or summary.get("accepted_blocks") or []
    if isinstance(blocks, list):
        return f"{fixed}-B{len(blocks)}"
    return fixed


def _infer_suffix_weight(summary: dict[str, Any]) -> float | None:
    records = summary.get("records") or []
    for record in records:
        for block in record.get("blocks", []):
            if "suffix_linear_weight" in block:
                return float(block["suffix_linear_weight"])
    return None


def _candidate_seconds(summary: dict[str, Any]) -> float | None:
    cost = summary.get("cost") or {}
    if "candidate_construction_seconds" in cost:
        return float(cost["candidate_construction_seconds"])
    return None


def _elapsed_seconds(summary: dict[str, Any]) -> float | None:
    cost = summary.get("cost") or {}
    if "elapsed_seconds" in cost:
        return float(cost["elapsed_seconds"])
    return None


def load_run(run_dir: Path, label: str | None = None) -> dict[str, Any]:
    summary = _read_json(run_dir / "result_summary.json")
    wiki = _read_json(run_dir / "quality" / "wikitext2_ppl_full.json")
    c4 = _read_json(run_dir / "quality" / "c4_ppl_full.json")
    six = _read_json(run_dir / "quality" / "six_tasks_full.json")
    bitwidth = _read_json(run_dir / "quality" / "effective_bitwidth.json")

    scores = _six_task_scores(six)
    macro = sum(scores.values()) / len(scores)
    model_label = label or _infer_model_label(run_dir, bitwidth, six)
    packed = bitwidth.get("packed_checkpoint", {}).get("effective_average_bits")
    algorithmic = bitwidth.get("algorithmic", {}).get("effective_average_bits")
    accepted = summary.get("accepted_blocks") or []
    materialized = summary.get("materialized_blocks") or []

    return {
        "model": model_label,
        "run_dir": _repo_path(run_dir),
        "budget": _infer_budget_label(summary),
        "accepted_blocks": accepted,
        "materialized_blocks": materialized,
        "suffix_linear_weight": _infer_suffix_weight(summary),
        "wikitext2_ppl": float(wiki["perplexity"]),
        "c4_ppl": float(c4["perplexity"]),
        "six_task_macro": macro,
        "task_scores": scores,
        "packed_avg_bits": float(packed) if packed is not None else None,
        "algorithmic_avg_bits": float(algorithmic) if algorithmic is not None else None,
        "selection_frozen_before_quality": bool(summary.get("selection_frozen_before_quality")),
        "quality_metrics_read": bool(summary.get("quality_metrics_read")),
        "heldout_or_test_read": bool(summary.get("heldout_or_test_read")),
        "candidate_seconds": _candidate_seconds(summary),
        "elapsed_seconds": _elapsed_seconds(summary),
        "status": summary.get("status"),
    }


def parse_anchor_metrics(specs: list[str]) -> dict[str, AnchorMetrics]:
    anchors: dict[str, AnchorMetrics] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"invalid --anchor spec, expected MODEL:key=value,...: {spec}")
        model, raw_metrics = spec.split("=", 1)
        values: dict[str, float] = {}
        for item in raw_metrics.split(","):
            if not item:
                continue
            if ":" in item:
                key, value = item.split(":", 1)
            elif "=" in item:
                key, value = item.split("=", 1)
            else:
                raise ValueError(f"invalid anchor metric {item!r}")
            values[key.strip().lower()] = float(value)
        anchors[model.strip()] = AnchorMetrics(
            wikitext2_ppl=values.get("wiki", values.get("wikitext2", values.get("wikitext2_ppl"))),
            c4_ppl=values.get("c4", values.get("c4_ppl")),
            six_task_macro=values.get("macro", values.get("six_task_macro")),
            packed_avg_bits=values.get("bits", values.get("packed_avg_bits")),
        )
    return anchors


def _parse_labeled_run(spec: str) -> tuple[Path, str | None]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return Path(path), label
    return Path(spec), None


def build_summary(run_specs: list[str], anchors: dict[str, AnchorMetrics]) -> dict[str, Any]:
    rows = []
    for spec in run_specs:
        run_dir, label = _parse_labeled_run(spec)
        run_path = run_dir if run_dir.is_absolute() else ROOT / run_dir
        row = load_run(run_path, label=label)
        anchor = anchors.get(row["model"])
        if anchor:
            row["anchor"] = {
                "wikitext2_ppl": anchor.wikitext2_ppl,
                "c4_ppl": anchor.c4_ppl,
                "six_task_macro": anchor.six_task_macro,
                "packed_avg_bits": anchor.packed_avg_bits,
            }
            row["delta"] = {
                "wikitext2_ppl": None if anchor.wikitext2_ppl is None else row["wikitext2_ppl"] - anchor.wikitext2_ppl,
                "c4_ppl": None if anchor.c4_ppl is None else row["c4_ppl"] - anchor.c4_ppl,
                "six_task_macro": None if anchor.six_task_macro is None else row["six_task_macro"] - anchor.six_task_macro,
                "packed_avg_bits": None if anchor.packed_avg_bits is None or row["packed_avg_bits"] is None else row["packed_avg_bits"] - anchor.packed_avg_bits,
            }
        rows.append(row)

    return {
        "method": "SPCR-result-summary-v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu_only": True,
        "runs": rows,
    }


def render_markdown(summary: dict[str, Any], title: str) -> str:
    rows = summary["runs"]
    lines = [
        f"# {title}",
        "",
        f"**生成时间**：{summary['generated_at']}  ",
        "**生成方式**：CPU-only JSON artifact summary；未加载模型、未启动 GPU、未运行 lm_eval。",
        "",
        "## 实验目的",
        "",
        "汇总已冻结的 SPCR（Suffix-Projected Candidate Refinement）机制消融与多预算/多模型结果，使后续 run 只需提供机器可读 JSON 证据即可自动写入 `report/`。",
        "",
        "## 实验原理",
        "",
        "SPCR 在候选块构造阶段读取 anchor 后缀 NLL cotangent，以 `<g_l, h_l(candidate)-h_l(anchor)>` 作为后缀传播一阶代理；该代理与局部重构梯度做范数匹配后单步更新，并投影回既有 QDQ 部署约束。本汇总脚本不执行该算法，只审计和整理已有产物。",
        "",
        "## 实验步骤",
        "",
        "1. 读取每个 run 的 `result_summary.json`，确认选择冻结、候选证书、接受块和成本字段。",
        "2. 读取 `quality/wikitext2_ppl_full.json`、`quality/c4_ppl_full.json`、`quality/six_tasks_full.json` 与 `quality/effective_bitwidth.json`。",
        "3. 计算六任务 macro、可选 anchor delta，并生成 Markdown 表格。",
        "4. 将报告写入 `report/`；不修改 runner、不覆盖输入证据。",
        "",
        "## 实验配置",
        "",
        "| 模型 | 预算/块 | suffix weight | 选择冻结 | 读取质量参与选择 | run 目录 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        blocks = row.get("materialized_blocks") or row.get("accepted_blocks") or []
        lines.append(
            "| {model} | {budget} / `{blocks}` | {suffix} | {frozen} | quality={quality}, heldout={heldout} | `{run}` |".format(
                model=row["model"],
                budget=row["budget"],
                blocks=blocks,
                suffix=_fmt_float(row.get("suffix_linear_weight"), 3),
                frozen=row["selection_frozen_before_quality"],
                quality=row["quality_metrics_read"],
                heldout=row["heldout_or_test_read"],
                run=row["run_dir"],
            )
        )

    lines += [
        "",
        "## 实验结果",
        "",
        "| 模型 | 预算/块 | WikiText-2 PPL↓ | C4 PPL↓ | 六任务 macro↑ | packed avg bits | 候选构造(s) | run elapsed(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        blocks = row.get("materialized_blocks") or row.get("accepted_blocks") or []
        lines.append(
                "| {model} | {budget} / `{blocks}` | {wiki} | {c4} | {macro} | {bits} | {candidate_seconds} | {elapsed_seconds} |".format(
                model=row["model"],
                budget=row["budget"],
                blocks=blocks,
                wiki=_fmt_float(row["wikitext2_ppl"], 6),
                c4=_fmt_float(row["c4_ppl"], 6),
                macro=_fmt_float(row["six_task_macro"], 6),
                bits=_fmt_float(row.get("packed_avg_bits"), 6),
                candidate_seconds=_fmt_float(row.get("candidate_seconds"), 2),
                elapsed_seconds=_fmt_float(row.get("elapsed_seconds"), 2),
            )
        )

    if any("anchor" in row for row in rows):
        lines += [
            "",
            "## 相对 anchor 变化",
            "",
            "| 模型 | WikiText-2 PPL 改善 | C4 PPL 改善 | 六任务 macro 变化 | packed avg bits Δ |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in rows:
            anchor = row.get("anchor", {})
            lines.append(
                "| {model} | {wiki} | {c4} | {macro} | {bits} |".format(
                    model=row["model"],
                    wiki=_fmt_percent_delta(row.get("wikitext2_ppl"), anchor.get("wikitext2_ppl"), True),
                    c4=_fmt_percent_delta(row.get("c4_ppl"), anchor.get("c4_ppl"), True),
                    macro=_fmt_percent_delta(row.get("six_task_macro"), anchor.get("six_task_macro"), False),
                    bits=_fmt_float(row.get("delta", {}).get("packed_avg_bits"), 9),
                )
            )

    lines += [
        "",
        "## 六任务明细",
        "",
        "| 模型 | " + " | ".join(TASK_LABELS.get(task, task) for task in DEFAULT_TASK_ORDER) + " | Macro |",
        "|---|" + "|".join(["---:"] * (len(DEFAULT_TASK_ORDER) + 1)) + "|",
    ]
    for row in rows:
        task_scores = row["task_scores"]
        cells = [_fmt_float(task_scores.get(task), 6) for task in DEFAULT_TASK_ORDER]
        lines.append(f"| {row['model']} | " + " | ".join(cells) + f" | {_fmt_float(row['six_task_macro'], 6)} |")

    lines += [
        "",
        "## 结论与局限",
        "",
        "- 本报告只证明输入 run 的冻结产物与质量评测结果之间的汇总关系；它不是新的训练或评测。",
        "- 若提供 anchor 指标，delta 表可用于同位宽质量恢复论证；若未提供 anchor，本报告只给出 SPCR run 的绝对指标。",
        "- 多预算消融可通过重复传入多个 `--run-dir` 完成，脚本会按 run 独立读取证据并合并成同一报告。",
        "",
        "## 原始证据",
        "",
    ]
    for row in rows:
        lines.append(f"- `{row['run_dir']}`")
    return "\n".join(lines) + "\n"


def _safe_output_path(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True, help="Run directory, or LABEL=run_dir. Repeatable.")
    parser.add_argument(
        "--anchor",
        action="append",
        default=[],
        help="Optional anchor metrics: MODEL=wiki:...,c4:...,macro:...,bits:...",
    )
    parser.add_argument("--title", default="SPCR 机制消融与多预算结果汇总")
    parser.add_argument("--timestamp", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, default=None, help="Markdown output path. Defaults to report/spcr_result_summary_<timestamp>.md")
    parser.add_argument("--json-output", type=Path, default=None, help="Optional machine-readable summary JSON output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    anchors = parse_anchor_metrics(args.anchor)
    summary = build_summary(args.run_dir, anchors)
    output = args.output or ROOT / "report" / f"spcr_result_summary_{args.timestamp}.md"
    output = output if output.is_absolute() else ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    _safe_output_path(output).write_text(render_markdown(summary, args.title), encoding="utf-8")

    json_output = args.json_output
    if json_output is not None:
        json_output = json_output if json_output.is_absolute() else ROOT / json_output
        json_output.parent.mkdir(parents=True, exist_ok=True)
        _safe_output_path(json_output).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(_repo_path(output))


if __name__ == "__main__":
    main()
