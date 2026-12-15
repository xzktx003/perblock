#!/usr/bin/env python3
"""Verify Llama 3.1-70B fixed-window calibration does not require a pad ID."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from transformers import AutoTokenizer

from research_propagation.data_role_manifest import (
    UNIFIED_METHOD_20261021,
    assert_tokenizer_matches,
    load_manifest,
    tokens_for_role,
)


PROJECT = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock")
MODEL = Path("/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF")
RUNTIME = PROJECT / "code/table_fill_runtime_20261021"
MANIFEST = RUNTIME / "code/research_propagation/configs/data_roles/llama31_70b_instruct_unified_roles_seed42_20261024-1945.json"
RESULTS = RUNTIME / "code/research_propagation/results/feishu_gaps_20261021/logs"
REPORTS = PROJECT / "report"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stamp", default=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()

    manifest = load_manifest(MANIFEST, required_roles=("source_reconstruction",))
    if manifest.get("method") != UNIFIED_METHOD_20261021:
        raise RuntimeError(f"unexpected calibration manifest method: {manifest.get('method')}")
    assert_tokenizer_matches(manifest, str(MODEL))
    role = manifest["roles"]["source_reconstruction"]
    windows = tokens_for_role(manifest, "source_reconstruction")
    if len(windows) != 320 or int(role.get("seqlen", 0)) != 4096:
        raise RuntimeError(f"expected exactly 320x4096 source windows; found {len(windows)} x {role.get('seqlen')}")
    if any(len(window) != 4096 for window in windows):
        raise RuntimeError("at least one source window is not fixed at 4096 tokens")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    pad_occurrences = None if pad_token_id is None else sum(
        token == int(pad_token_id) for window in windows for token in window
    )
    if pad_occurrences not in (None, 0):
        raise RuntimeError(f"padding token occurs in fixed-length source windows: id={pad_token_id}, count={pad_occurrences}")

    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    stamp = args.stamp
    payload = {
        "status": "preflight_passed",
        "purpose": "Validate the exact no-padding calibration-window policy before running full Llama3.1-70B AutoRound.",
        "stamp": stamp,
        "model": str(MODEL),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "tokenizer_class": type(tokenizer).__name__,
        "pad_token_id": pad_token_id,
        "pad_token_occurrences": pad_occurrences,
        "window_policy": "fixed-length concatenated token windows; no padding is applied",
        "calibration_dataset": role["dataset"],
        "window_count": len(windows),
        "sequence_length": int(role["seqlen"]),
        "seed": int(manifest["seed"]),
        "manifest": str(MANIFEST),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "tokenizer_identity_check": "passed",
        "gpu_used": False,
    }
    result_path = RESULTS / f"llama31_70b_autoround_pad_preflight_{stamp}.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report_path = REPORTS / f"llama31_70b_autoround_pad_preflight_{stamp}_实验报告.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join([
        f"# Llama3.1-70B AutoRound padding 策略预检（{stamp}）", "",
        "## 实验目的", "",
        "确认 70B AutoRound 的校准样本为固定长度且不依赖 tokenizer padding ID，避免把 Qwen 专用的 pad-ID 检查错误套用到 Llama tokenizer。", "",
        "## 实验原理", "",
        "数据角色清单直接保存 320 条完整 4096-token 源重建窗口。若 tokenizer 未定义 pad token，且窗口由连续 token 流切片而非 padding 构成，则不存在需要忽略的 padding token；若定义 pad ID，则逐 token 确认窗口中未出现该 ID。", "",
        "## 实验步骤", "",
        "1. 校验冻结数据角色清单的模型 tokenizer 身份、seed、样本数和序列长度。",
        "2. 在离线模式加载本地 Llama3.1-70B tokenizer，不加载 70B 权重、不占用 GPU。",
        "3. 检查 320 个窗口均为 4096 token，并验证 pad ID 不存在或未出现在样本中。", "",
        "## 实验配置", "", "| 项目 | 配置 |", "|---|---|",
        f"| 模型 | `{MODEL}` |", f"| 校准集 | {role['dataset']}，320×4096，seed={manifest['seed']} |",
        "| 测试工具 | Transformers AutoTokenizer + 仓库 data-role manifest 校验器 |",
        "| 设备 | CPU-only tokenizer/manifest 检查；未占用 GPU |",
        f"| 结果文件 | `{result_path}` |", "",
        "## 实验结果", "",
        f"预检状态：**{payload['status']}**；tokenizer={payload['tokenizer_class']}；pad_token_id={pad_token_id!r}；窗口数={len(windows)}；长度={role['seqlen']}。", "",
        "## 适用范围", "",
        "该预检只验证固定长度校准窗口的 padding 假设，不代表 AutoRound 已成功初始化或量化完成。完整量化仍需在独占 GPU 资源上执行并检查最终质量指标。", "",
    ]), encoding="utf-8")
    payload["result_path"] = str(result_path)
    payload["report_path"] = str(report_path)
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
