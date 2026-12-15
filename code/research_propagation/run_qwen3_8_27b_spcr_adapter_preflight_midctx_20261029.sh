#!/usr/bin/env bash
set -Eeuo pipefail

GPU=${1:?one physical GPU index required}
STAMP=${2:?timestamp required}
ANCHOR=${3:?clean AutoRound text checkpoint required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be a physical index from 0 to 7" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3.8-27B
TEXT_SOURCE="$RUNTIME_ROOT/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158"
PREFLIGHT="$PROJECT_ROOT/code/research_propagation/preflight_spcr_qwen35_20261012.py"
OUT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_8_27b_spcr_adapter_preflight_midctx_$STAMP"
REPORT="$PROJECT_ROOT/report/qwen3_8_27b_spcr_adapter_preflight_midctx_${STAMP}_实验报告.md"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

[[ -s "$ANCHOR/config.json" && -s "$TEXT_SOURCE/language_scope_manifest.json" && -s "$PREFLIGHT" ]] || {
  echo "missing clean anchor, exact language source, or adapter preflight" >&2
  exit 2
}
[[ ! -e "$OUT" && ! -e "$REPORT" ]] || { echo "refusing to reuse existing output/report" >&2; exit 2; }
mkdir -p "$OUT"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/code:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

START_EPOCH=$(date +%s)
"$PYTHON" -u "$PREFLIGHT" \
  --full-source "$SOURCE" --text-source "$TEXT_SOURCE" --anchor "$ANCHOR" \
  --output-dir "$OUT/preflight" --seqlen 256 --linear-block 0 --full-block 3 \
  --expected-layers 64 --expected-language-tensors 851 --trust-remote-code \
  > "$OUT/preflight.log" 2>&1

STATUS=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$OUT/preflight/preflight.json")
END_EPOCH=$(date +%s)
"$PYTHON" - "$OUT" "$REPORT" "$GPU" "$STAMP" "$SOURCE" "$TEXT_SOURCE" "$ANCHOR" "$STATUS" "$((END_EPOCH-START_EPOCH))" <<'PY'
import json
import sys
from pathlib import Path

root, report_path = map(Path, sys.argv[1:3])
gpu, stamp, source, text_source, anchor, status, wall_seconds = sys.argv[3:]
payload = json.loads((root / "preflight/preflight.json").read_text())
checks = payload.get("checks", {})
passed = [name for name, check in checks.items() if isinstance(check, dict) and check.get("passed") is True]
failed = [name for name, check in checks.items() if isinstance(check, dict) and check.get("passed") is False]
text = f'''# Qwen3.8-27B SPCR 架构适配预检

## 实验目的

在启动 Qwen3.8-27B 的完整 SPCR 质量实验前，确认无损语言模型转换、64层混合注意力边界梯度、后缀重放、候选打包和整模重载流程在真实检查点上可用。

## 实验原理

保持原始条件生成模型与文本 backbone 结构；以同一输入比较二者 logits，逐层检查锚点语言 decoder 的有限梯度；分别覆盖 linear-attention 和 full-attention 层，验证混合层后缀重放以及候选物化后的整模输出。

## 实验步骤

1. 读取 Qwen3.8-27B BF16 源模型、无损 text-only 源模型及 AutoRound clean anchor。
2. 在物理 GPU {gpu} 上，以256-token确定性输入验证 full-source/text-source logits 一致性。
3. 检查64层锚点边界梯度，并在第0层 linear-attention、第3层 full-attention各执行一次候选更新与打包。
4. 物化候选并重载完整打包检查点，核对 logits 与 NLL 容差。
5. 将本预检标记为工程兼容性证据；它不产生论文质量指标，不代替正式 SPCR 实验。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3.8-27B；64层混合语言 backbone |
| 源模型 | `{source}` |
| 无损 text source | `{text_source}` |
| AutoRound anchor | `{anchor}` |
| 覆盖层 | layer 0 linear-attention；layer 3 full-attention |
| 输入长度 | 256 tokens；seed42 |
| 设备 | 服务器28物理 GPU {gpu}；单卡 |
| 预检程序 | `preflight_spcr_qwen35_20261012.py`；期望851个语言张量、64层 |
| 运行耗时 | {wall_seconds} 秒 |

## 实验结果

- 状态：`{status}`
- 通过项：{", ".join(passed) if passed else "无"}
- 未通过项：{", ".join(failed) if failed else "无"}
- 峰值 CUDA allocated bytes：`{payload.get('peak_cuda_allocated_bytes')}`
- 详细证据：`{root / 'preflight/preflight.json'}`

## 结果边界

该预检只确认真实架构下的加载、梯度、混合后缀和物化兼容性。它没有运行生产长度的校准或任何正式质量评估，不能填入论文主表。
'''
report_path.write_text(text, encoding="utf-8")
if status != "passed":
    raise SystemExit(f"Qwen3.8-27B adapter preflight did not pass: {status}")
PY

printf 'status=completed\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT" "$REPORT" > "$OUT/COMPLETED.txt"
