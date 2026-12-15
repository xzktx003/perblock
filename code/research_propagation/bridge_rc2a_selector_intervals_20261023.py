#!/usr/bin/env python3
"""Add the FS-CBA proxy-interval view to an immutable RC2A selector copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(row: dict[str, Any], key: str, block: int) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key} for block {block}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    source = args.selector.resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("selection_split") != "train":
        raise ValueError("expected a train-only RC2A selector object")
    if payload.get("quality_metrics_read") is not False:
        raise ValueError("RC2A selector consumed quality metrics")
    if payload.get("heldout_or_test_read") is not False:
        raise ValueError("RC2A selector consumed held-out/test input")
    if payload.get("candidate_checkpoint_written") is not False:
        raise ValueError("RC2A selector wrote a candidate checkpoint")

    queue = payload.get("ordered_acquisition_queue")
    all_blocks = payload.get("selection", {}).get("all_blocks")
    if not isinstance(queue, list) or not queue or not isinstance(all_blocks, list):
        raise ValueError("selector must include an ordered queue and aggregate RC2A rows")
    if len(queue) != len(set(int(block) for block in queue)):
        raise ValueError("selector queue contains duplicate blocks")

    intervals: dict[str, dict[str, float]] = {}
    for row in all_blocks:
        block = int(row["block"])
        key = str(block)
        if key in intervals:
            raise ValueError(f"duplicate aggregate block row: {block}")
        intervals[key] = {
            "proxy_mean": _finite(row, "score_mean", block),
            "proxy_lcb": _finite(row, "score_lcb", block),
            "proxy_ucb": _finite(row, "score_ucb", block),
        }
    if any(str(int(block)) not in intervals for block in queue):
        raise ValueError("an acquired block lacks a finite RC2A interval")

    adapted = dict(payload)
    adapted["intervals"] = intervals
    adapted["schema_adapter"] = {
        "name": "rc2a_aggregate_to_fscba_proxy_intervals_v1",
        "source_selector": str(source),
        "source_selector_sha256": _sha256(source),
        "mapping": {
            "proxy_mean": "selection.all_blocks[].score_mean",
            "proxy_lcb": "selection.all_blocks[].score_lcb",
            "proxy_ucb": "selection.all_blocks[].score_ucb",
        },
        "queue_preserved": True,
        "heldout_or_test_read": False,
        "quality_metrics_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite an existing selector or report")
    args.output.write_text(json.dumps(adapted, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output_hash = _sha256(args.output)

    report = f'''# Llama-2-7B RC2A selector schema bridge

## 实验目的

将已经冻结的 Llama-2-7B train-only RC2A 层排序，映射为后续 FS-CBA runner 需要的 proxy interval 字段，以便恢复尚未进入候选训练的参数实验。此操作不重新选择层，也不运行量化或模型评测。

## 实验原理

原 selector 已保存逐层 RC2A 聚合量。对每个 block 直接把 `score_mean`、`score_lcb`、`score_ucb` 映射为 `proxy_mean`、`proxy_lcb`、`proxy_ucb`。映射只补齐接口字段，原有 acquisition queue、排序分数和训练折不变；脚本校验 train-only 标记及队列完整性，且不读取验证/测试质量结果。

## 实验步骤

1. 读取原始 selector 的 `selection.all_blocks` 聚合结果。
2. 校验每个 block 的三项区间值有限，且冻结队列中的层都有对应区间。
3. 输出独立的适配 selector，不覆盖原始 selector。
4. 保存输入与输出 SHA256、字段映射和队列保留记录。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Llama-2-7B，32 层 |
| selector | RC2A train-only；原参数权重与候选队列保持不变 |
| 设备 | CPU JSON 映射；不占用 GPU |
| 输入 | `{source}` |
| 输入 SHA256 | `{_sha256(source)}` |
| 输出 | `{args.output.resolve()}` |
| 输出 SHA256 | `{output_hash}` |
| held-out/test | 未读取 |

## 实验结果

| 项目 | 结果 |
|---|---|
| block 数 | {len(intervals)} |
| 冻结候选队列 | `{queue}` |
| 队列是否保持 | 是 |
| selector schema | 已包含 FS-CBA `intervals` |
| 模型训练/质量评测 | 未运行 |

## 结果文件

- 适配 selector：`{args.output.resolve()}`
- 原 selector：`{source}`
- 适配报告：`{args.report.resolve()}`
'''
    args.report.write_text(report, encoding="utf-8")
    print(json.dumps({"queue": queue, "blocks": len(intervals), "output": str(args.output), "sha256": output_hash}, ensure_ascii=False))


if __name__ == "__main__":
    main()
