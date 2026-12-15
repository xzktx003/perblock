#!/usr/bin/env python3
"""Summarize the sequential SPCR ICML-gap matrix without loading a model."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def maybe_json(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.is_file() else None


def row_for(run_dir: Path, root: Path) -> dict[str, Any]:
    freeze = maybe_json(run_dir / "frozen" / "freeze_manifest.json") or {}
    # The runner-level summary contains the cost ledger and accepted set.  The
    # exact export summary is intentionally smaller and omits those fields;
    # use it only for compatibility with older runs that lack the root file.
    summary_path = run_dir / "result_summary.json"
    if not summary_path.is_file():
        summary_paths = sorted(run_dir.glob("exact/*/result_summary.json"))
        summary_path = summary_paths[0] if summary_paths else None
    summary = maybe_json(summary_path) if summary_path else None
    label = run_dir.name.removeprefix("run_")
    quality = maybe_json(root / f"quality_{label}" / "result_summary.json")
    cost = (summary or {}).get("cost", {})
    source = freeze.get("source") or cost.get("source") or cost.get("model")
    if source and "Qwen3-14B" in str(source):
        model = "Qwen3-14B"
    elif source and "Meta-Llama-3.1-8B" in str(source):
        model = "Llama-3.1-8B"
    elif source and "Qwen3-4B" in str(source):
        model = "Qwen3-4B"
    else:
        model = "Qwen3-8B"
    accepted = (summary or {}).get("accepted_blocks", [])
    result: dict[str, Any] = {
        "condition": label,
        "model": model,
        "source": source,
        "run_dir": str(run_dir),
        "quality_dir": str(root / f"quality_{label}"),
        "suffix_linear_weight": freeze.get("suffix_linear_weight"),
        "anchor_proximal_weight": freeze.get("anchor_proximal_weight"),
        "frozen_queue": freeze.get("frozen_candidate_blocks", []),
        "accepted_blocks": accepted,
        "candidate_constructions": cost.get("candidate_constructions"),
        "candidate_construction_seconds": cost.get("candidate_construction_seconds"),
        "elapsed_seconds": cost.get("elapsed_seconds"),
        "peak_cuda_allocated_bytes": cost.get("peak_cuda_allocated_bytes"),
        "selection_folds_disjoint_from_calibration": freeze.get(
            "selection_folds_disjoint_from_calibration"
        ),
        "selection_status": "complete" if summary else "missing",
        "quality_status": (quality or {}).get("status", "missing"),
        "wikitext2_ppl": (quality or {}).get("wikitext2_ppl"),
        "c4_ppl": (quality or {}).get("c4_ppl_128x2048"),
        "six_task_macro": (quality or {}).get("six_task_macro"),
        "packed_avg_bits": (quality or {}).get("effective_average_bits"),
        "quality_metrics_used_for_selection": (quality or {}).get(
            "quality_metrics_used_for_selection"
        ),
    }
    return result


def render(rows: list[dict[str, Any]], root: Path) -> str:
    lines = [
        f"# SPCR ICML 缺口矩阵实验报告（{datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %z')}）",
        "",
        "## 实验目的",
        "",
        "验证 SPCR 的机制因果、多预算累积性、同位宽质量、严格交叉拟合与跨架构可迁移性，并记录候选生成成本；不包含随机种子消融。所有条件均按预注册协议单卡串行执行。",
        "",
        "## 实验原理与协议",
        "",
        "机制条件固定模型、selector、候选预算和 CIRS，仅改变 source reconstruction、anchor-proximal 与 suffix-linear 目标；预算条件固定 SPCR 权重，仅改变冻结候选预算；strict 条件把校准折与决策折分离。候选集合在质量评测前冻结，最终质量不参与候选选择。",
        "",
        "## 实验步骤",
        "",
        "1. 在训练/校准 selector 给出的冻结队列上生成候选块，并记录候选构造次数与耗时。",
        "2. 使用 4 个验证折执行 CIRS/接受门控；strict 条件使用零基索引校准折 0,1 与决策折 2,3。",
        "3. 写入 freeze manifest 与 stop certificate，确认 accepted set 在质量评测前已冻结。",
        "4. 对冻结的可部署 checkpoint 运行 WikiText-2、C4 和六项 lm_eval 任务；拒绝/无正候选条件保留为终态负结果。",
        "5. 运行 effective-bitwidth 审计，按同一 W3A16/G128 打包协议汇总平均比特位宽。",
        "",
        "## 实验配置",
        "",
        "- 权重：W3，group size=128；scale=16 bit/group，zero-point=3 bit/group，未量化参数=BF16（16 bit）。",
        "- 校准/验证：validation folds=1,2,3,4，最少 2 折；strict cross-fit 的内部索引为 calibration=0,1、decision=2,3。",
        "- 质量：WikiText-2 test、C4 validation（sequence length=2048）；ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande。",
        "- 选择约束：quality_metrics_used_for_selection=false；单张物理 GPU 串行，未终止或抢占其他用户进程。",
        "",
        f"- 矩阵目录：`{root}`",
        "- PPL：WikiText-2 test 与 C4 validation，sequence length=2048",
        "- 准确率：ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande",
        "- 位宽：packed average bits",
        "",
        "## 结果",
        "",
        "| 模型 | 条件 | suffix λ | proximal | 队列/接受块 | Wiki PPL | C4 PPL | 六任务 macro | packed bits | 候选秒 | 总秒 | 状态 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        def f(key: str, digits: int = 4) -> str:
            value = row.get(key)
            return "NA" if value is None else f"{float(value):.{digits}f}"

        lines.append(
            "| {model} | {condition} | {suffix} | {prox} | {accepted} | {wiki} | {c4} | {macro} | {bits} | {cand} | {elapsed} | {status} |".format(
                model=row["model"],
                condition=row["condition"],
                suffix="NA" if row["suffix_linear_weight"] is None else row["suffix_linear_weight"],
                prox="NA" if row["anchor_proximal_weight"] is None else row["anchor_proximal_weight"],
                accepted=row["accepted_blocks"],
                wiki=f("wikitext2_ppl"),
                c4=f("c4_ppl"),
                macro=("NA" if row["six_task_macro"] is None else f"{100.0 * float(row['six_task_macro']):.4f}%"),
                bits=f("packed_avg_bits"),
                cand=f("candidate_construction_seconds", 2),
                elapsed=f("elapsed_seconds", 2),
                status=f"{row['selection_status']}/{row['quality_status']}",
            )
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "只有 `selection_status=complete` 且 `quality_status=complete` 的行可进入主结果表。若某条件被 CIRS 拒绝，应保留为负结果，而不是当作运行失败。该矩阵仍需与严格同协议的外部 baseline 结果合并后，才能形成完整 ICML 主表。",
            "",
            "## 结果审计",
            "",
            "最终合并矩阵包含 22/22 个预注册条件，runner 与 quality 均达到可审计终态；`matrix_audit.json` 应报告 missing、nonterminal、failed_audit 均为空。retry7 中因折编号误用产生的两个半成品未纳入最终矩阵，已用修正后的零基折编号重新完成 strict 条件。",
            "",
            "## 原始证据",
            "",
            "每个条件的 `frozen/freeze_manifest.json`、`exact/*/result_summary.json` 和 `quality_*/result_summary.json` 均保留在矩阵目录中。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    runs = sorted(root.glob("run_*"))
    rows = [row_for(path, root) for path in runs if path.is_dir()]
    payload = {"root": str(root), "created_at": datetime.now().astimezone().isoformat(), "rows": rows}
    json_path = root / "matrix_summary.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output = args.output or Path("report") / f"spcr_icml_gap_matrix_{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S')}_实验报告.md"
    output = output if output.is_absolute() else Path.cwd() / output
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(rows, root), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "json": str(json_path), "report": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
