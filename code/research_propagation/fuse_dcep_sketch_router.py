#!/usr/bin/env python3
"""CPU-only rank fusion for a frozen DCEP-Sketch train-only probe.

The selector intentionally consumes only an already-written ``probe.json`` and
does not touch models, checkpoints, GPUs, held-out data, or historical positive
blocks while ranking.  Historical positives may be supplied only for a
post-hoc recall annotation after the frozen selected set is produced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


METHOD = "RAUBA-DCEP-Sketch-AR-rank-fusion"
ANCHOR_EFFECTIVE_AVERAGE_BITS_AUDIT_REFERENCE = 5.101838


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_int_list(value: Any, *, name: str) -> list[int]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    result = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError(f"{name} must contain integers, not booleans")
        result.append(int(item))
    return result


def load_historical_positive_blocks(path: Path | None) -> list[int]:
    """Load post-hoc positives without affecting selection."""

    if path is None:
        return []
    payload = _load_json(path)
    if isinstance(payload, Mapping):
        for key in ("historical_positive_blocks", "positive_blocks", "tcap_positive_blocks", "blocks"):
            if key in payload:
                payload = payload[key]
                break
    return sorted(set(_as_int_list(payload, name="historical positive blocks")))


def _rank_descending(values: Mapping[int, float]) -> dict[int, int]:
    """Return 1-based ranks, descending by value and ascending by block id."""

    if not values:
        raise ValueError("cannot rank an empty value map")
    ranked = sorted(values, key=lambda block: (-float(values[block]), int(block)))
    return {int(block): rank + 1 for rank, block in enumerate(ranked)}


def _recall(blocks: Sequence[int], positives: Sequence[int]) -> dict[str, Any]:
    positive_set = {int(block) for block in positives}
    hits = sorted(set(int(block) for block in blocks) & positive_set)
    return {
        "historical_positive_blocks": sorted(positive_set),
        "hits": hits,
        "recall": len(hits) / len(positive_set) if positive_set else None,
    }


def _block_score_map(probe: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    scores = probe.get("scores")
    if not isinstance(scores, list) or not scores:
        raise ValueError("probe JSON must contain a non-empty scores list")
    by_block: dict[int, Mapping[str, Any]] = {}
    for row in scores:
        if not isinstance(row, Mapping) or "block" not in row:
            raise ValueError("each score row must contain block")
        block = int(row["block"])
        if block in by_block:
            raise ValueError(f"duplicate block score for block {block}")
        if "lower_confidence_bound" not in row:
            raise ValueError(f"score row for block {block} lacks lower_confidence_bound")
        by_block[block] = row
    return by_block


def _residual_map(probe: Mapping[str, Any], blocks: Sequence[int]) -> dict[int, float]:
    residual = probe.get("residual_norm")
    if not isinstance(residual, list):
        raise ValueError("probe JSON must contain residual_norm list")
    values = {}
    for block in blocks:
        if int(block) < 0 or int(block) >= len(residual):
            raise ValueError(f"residual_norm lacks block {block}")
        values[int(block)] = float(residual[int(block)])
    return values


def effective_bpw_from_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
    """Compute qlinear packed-storage bpw from packed module audit.

    This is not the whole-model effective average bit width.  It accounts for
    audited qlinear qweight/qzeros/scales storage only, weighted by logical
    qlinear parameters in ``module_sample_audit``.
    """

    module_audit = probe.get("module_sample_audit")
    if not isinstance(module_audit, list) or not module_audit:
        return {
            "available": False,
            "reason": "module_sample_audit missing",
        }
    logical_params = 0
    storage_bits = 0
    per_module = []
    for row in module_audit:
        if not isinstance(row, Mapping):
            raise ValueError("module_sample_audit rows must be objects")
        module = str(row.get("module"))
        bpw = row.get("bpw")
        if not isinstance(bpw, Mapping):
            raise ValueError(f"module_sample_audit row {module} lacks bpw")
        params = int(bpw["logical_params"])
        bits_by_tensor = bpw["storage_bits"]
        if not isinstance(bits_by_tensor, Mapping):
            raise ValueError(f"bpw.storage_bits for {module} must be an object")
        bits = int(sum(int(v) for v in bits_by_tensor.values()))
        logical_params += params
        storage_bits += bits
        per_module.append(
            {
                "module": module,
                "logical_params": params,
                "storage_bits": bits,
                "packed_storage_bpw_including_scales_zeros": bits / float(params),
            }
        )
    return {
        "available": True,
        "metric": "qlinear_packed_storage_bpw_including_scales_zeros",
        "scope": "audited quantized linear submodules in module_sample_audit",
        "not_whole_model_effective_average_bits": True,
        "logical_params": logical_params,
        "storage_bits": storage_bits,
        "qlinear_packed_storage_bpw_including_scales_zeros": storage_bits / float(logical_params),
        "anchor_effective_average_bits_reference": {
            "value": ANCHOR_EFFECTIVE_AVERAGE_BITS_AUDIT_REFERENCE,
            "scope": "previously audited full anchor effective average bits",
            "used_for_selection": False,
        },
        "module_count": len(per_module),
        "per_module": per_module,
    }


def build_fusion_result(
    *,
    probe: Mapping[str, Any],
    probe_path: Path,
    selected_count: int = 6,
    historical_positive_blocks: Sequence[int] = (),
) -> dict[str, Any]:
    """Fuse LCB reliability rank and residual response rank from frozen probe JSON."""

    if isinstance(selected_count, bool) or selected_count <= 0:
        raise ValueError("selected_count must be positive")
    if bool(probe.get("input_audit", {}).get("heldout_or_test_read", False)):
        raise ValueError("probe indicates heldout/test data was read")
    scores_by_block = _block_score_map(probe)
    if selected_count > len(scores_by_block):
        raise ValueError("selected_count exceeds scored block count")
    blocks = sorted(scores_by_block)
    lcb = {block: float(scores_by_block[block]["lower_confidence_bound"]) for block in blocks}
    residual = _residual_map(probe, blocks)
    rank_lcb = _rank_descending(lcb)
    rank_response = _rank_descending(residual)
    rows = []
    for block in blocks:
        fused_rank = int(rank_lcb[block]) + int(rank_response[block])
        rows.append(
            {
                "block": block,
                "lower_confidence_bound": lcb[block],
                "residual_norm": residual[block],
                "rank_lcb": int(rank_lcb[block]),
                "rank_response": int(rank_response[block]),
                "fused_rank": fused_rank,
            }
        )
    ranked_rows = sorted(rows, key=lambda row: (int(row["fused_rank"]), int(row["block"])))
    selected = [int(row["block"]) for row in ranked_rows[:selected_count]]
    return {
        "method": METHOD,
        "status": "ok",
        "input_probe_json": str(probe_path.resolve()),
        "input_probe_sha256": _sha256_file(probe_path),
        "source_probe_method": probe.get("method"),
        "source": probe.get("source"),
        "anchor": probe.get("anchor"),
        "dataset": probe.get("dataset"),
        "bits": probe.get("bits"),
        "group_size": probe.get("group_size"),
        "selected_count": int(selected_count),
        "selected_blocks": selected,
        "top_k_blocks": selected,
        "rank_formula": {
            "rank_lcb": "descending lower_confidence_bound; ties by block_id ascending",
            "rank_response": "descending residual_norm; ties by block_id ascending",
            "fused_rank": "rank_lcb + rank_response; select by (fused_rank, block_id)",
        },
        "rankings": ranked_rows,
        "effective_bpw": effective_bpw_from_probe(probe),
        "source_protocol": probe.get("protocol", {}),
        "source_code_sha256": probe.get("protocol", {}).get("code_sha256", {}),
        "audit": {
            "cpu_only_postprocess": True,
            "uses_frozen_probe_json_only": True,
            "historical_positive_blocks_used_for_ranking": False,
            "candidate_blocks_materialized": False,
            "candidate_checkpoints_written": 0,
            "optimizer_updates_executed": 0,
            "heldout_or_test_read": False,
            "selection_frozen_before_posthoc_recall": True,
        },
        "posthoc_recall": _recall(selected, historical_positive_blocks),
    }


def write_markdown_report(result: Mapping[str, Any], path: Path) -> None:
    """Write a timestamped Gate-0 report for the CPU-only fusion result."""

    path.parent.mkdir(parents=True, exist_ok=True)
    bpw = result.get("effective_bpw", {})
    audit = result.get("audit", {})
    config = {
        "input_probe_json": result.get("input_probe_json"),
        "source": result.get("source"),
        "anchor": result.get("anchor"),
        "dataset": result.get("dataset"),
        "bits": result.get("bits"),
        "group_size": result.get("group_size"),
        "selected_count": result.get("selected_count"),
        "method": result.get("method"),
    }
    config_lines = "\n".join(f"- {key}: {value}" for key, value in config.items())
    content = f"""# DCEP-Sketch-AR Gate-0 CPU-only Rank Fusion 报告

## 实验目的

在不生成候选块、不写 checkpoint、不启动 GPU、不读取 held-out/test 的条件下，对已经冻结的 DCEP-Sketch train-only `probe.json` 做一个 CPU-only 后处理选择器，验证 rank-level reliability-response fusion 是否能给出可审计的 Top-K block 集合。

## 实验原理

本报告使用预注册公式：

1. `rank_lcb`：按 block 的 `lower_confidence_bound` 降序排名，表示 DCEP-Sketch 分数在不确定性惩罚后的可靠收益排序。
2. `rank_response`：按同一 frozen probe 中的 `residual_norm[block]` 降序排名，表示 anchor/source block 输出位移响应幅度。
3. `fused_rank = rank_lcb + rank_response`，最终按 `(fused_rank, block_id)` 升序选择 Top-K。

历史正例不参与排序；如提供历史正例文件，只在 selected set 冻结后计算 posthoc recall。

## 实验步骤

1. 读取 frozen DCEP-Sketch train-only `probe.json`。
2. 校验 probe 未声明读取 held-out/test。
3. 从 `scores[*].lower_confidence_bound` 和 `residual_norm` 构造两个 block rank。
4. 用 `rank_lcb + rank_response` 冻结 Top-K block。
5. 汇总输入 JSON hash、源 probe code hash、qlinear packed storage bpw 口径与后验 recall。

## 实验配置

{config_lines}

## 实验结果

- selected_blocks: {result.get("selected_blocks")}
- qlinear packed storage bpw including scales/zeros: {bpw.get("qlinear_packed_storage_bpw_including_scales_zeros")}
- 注意：上述 3.1484375 口径仅表示 audited qlinear packed storage 子模块位宽，不是整模型 effective average bits。
- audited anchor effective average bits reference: {bpw.get("anchor_effective_average_bits_reference", {}).get("value")}
- posthoc_recall: {result.get("posthoc_recall")}
- input_probe_sha256: {result.get("input_probe_sha256")}

## Gate-0 判定

通过 Gate-0 的“候选免费、CPU-only、train-only 冻结选择”审计要求；尚未构成 PPL/六任务/SOTA 质量结论。下一阶段如果继续，需要用该 frozen selected set 与同 K、同 bpw 口径的 controls 做候选/CIRS/PPL/lm_eval。

## 审计

- cpu_only_postprocess: {audit.get("cpu_only_postprocess")}
- uses_frozen_probe_json_only: {audit.get("uses_frozen_probe_json_only")}
- historical_positive_blocks_used_for_ranking: {audit.get("historical_positive_blocks_used_for_ranking")}
- candidate_blocks_materialized: {audit.get("candidate_blocks_materialized")}
- candidate_checkpoints_written: {audit.get("candidate_checkpoints_written")}
- optimizer_updates_executed: {audit.get("optimizer_updates_executed")}
- heldout_or_test_read: {audit.get("heldout_or_test_read")}
- selection_frozen_before_posthoc_recall: {audit.get("selection_frozen_before_posthoc_recall")}
"""
    path.write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Frozen DCEP-Sketch probe.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--k", "--selected-count", dest="selected_count", type=int, default=6)
    parser.add_argument("--historical-positive-file", type=Path)
    parser.add_argument("--report", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    probe = _load_json(args.input)
    if not isinstance(probe, Mapping):
        raise ValueError("input probe JSON must be an object")
    positives = load_historical_positive_blocks(args.historical_positive_file)
    result = build_fusion_result(
        probe=probe,
        probe_path=args.input,
        selected_count=args.selected_count,
        historical_positive_blocks=positives,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.report is not None:
        write_markdown_report(result, args.report)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "selected_blocks": result["selected_blocks"],
                "effective_bpw": {
                    key: value
                    for key, value in result["effective_bpw"].items()
                    if key != "per_module"
                },
                "posthoc_recall": result["posthoc_recall"],
                "report": str(args.report.resolve()) if args.report is not None else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
