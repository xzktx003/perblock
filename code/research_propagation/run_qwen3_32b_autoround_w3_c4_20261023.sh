#!/usr/bin/env bash
set -euo pipefail

# Refresh the current-protocol Qwen3-32B AutoRound anchor and add the
# 128x2048 C4 validation PPL used by the main comparison table.
GPU=${1:?physical GPU index required}
STAMP=${2:-20261023-053037}
BATCH_SIZE=${3:-2}
EVAL_BATCH_SIZE=${4:-8}

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
SCRIPT_DIR="$PROJECT_ROOT/code/research_propagation"
MODEL=/data01/home/zukang.xu/.cache/models/Qwen3-32B
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_32b_w3_autoround_full_128x2048_i200_${STAMP}"
REPORT="$PROJECT_ROOT/report/qwen3_32b_autoround_w3_c4_${STAMP}_实验报告.md"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

[[ -s "$MODEL/config.json" && -s "$MODEL/model.safetensors.index.json" ]] || {
  echo "Qwen3-32B source is not ready: $MODEL" >&2
  exit 2
}
[[ -s "$C4_ARROW" ]] || { echo "missing C4 validation Arrow: $C4_ARROW" >&2; exit 2; }
[[ ! -e "$RESULT_ROOT" ]] || { echo "refusing existing result directory: $RESULT_ROOT" >&2; exit 2; }

"$PYTHON" - "$MODEL" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (root / name).is_file()]
if config.get("model_type") != "qwen3" or int(config.get("num_hidden_layers", 0)) != 64:
    raise SystemExit("Qwen3-32B source identity check failed")
if len(shards) != 17 or missing:
    raise SystemExit(f"source checkpoint is incomplete: shards={len(shards)}, missing={missing}")
print(f"source_verified layers=64 shards={len(shards)}")
PY

PERBLOCK_RUN_STAMP="$STAMP" bash "$SCRIPT_DIR/run_autoround_full_w3_model_20260825.sh" \
  "$MODEL" qwen3_32b "$GPU" "$BATCH_SIZE" 1 "$EVAL_BATCH_SIZE"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$RESULT_ROOT/model" \
  --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 \
  --c4-arrow "$C4_ARROW" \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

"$PYTHON" - "$RESULT_ROOT" "$REPORT" <<'PY'
import json
import math
import sys
from pathlib import Path

root, report_path = map(Path, sys.argv[1:])
protocol = json.loads((root / "run_protocol.json").read_text())
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
six = json.loads((root / "six_tasks_full.json").read_text())
quality = json.loads((root / "quality_gate.json").read_text())
if not six.get("complete") or int(six.get("completed_tasks", 0)) != 6:
    raise SystemExit("six-task accuracy result is incomplete")
for name, value in (("WikiText-2", wiki.get("perplexity")), ("C4", c4.get("perplexity"))):
    if value is None or not math.isfinite(float(value)):
        raise SystemExit(f"invalid {name} PPL")
labels = {
    "arc_challenge": "ARC-Challenge (acc_norm)",
    "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)",
    "lambada_openai": "LAMBADA (acc)",
    "piqa": "PIQA (acc)",
    "winogrande": "WinoGrande (acc)",
}
rows = []
for key, label in labels.items():
    score = float(six["task_metrics"][key]["primary_score"])
    rows.append(f"| {label} | {100 * score:.4f}% |")
text = f'''# Qwen3-32B AutoRound W3A16/G128 基线与 C4 评测报告

## 实验目的

重建 Qwen3-32B 的当前协议 AutoRound W3A16/G128 锚点，并补充主表要求的 C4 128×2048 PPL，以支持与 SPCR 配对比较。

## 实验原理

AutoRound 在校准语料上逐块优化权重量化舍入与范围参数，冻结浮点权重。PPL 与零样本准确率从保存后的量化检查点重新加载评测；C4 指标固定使用 validation 的前 128 个样本、每个样本截取 2048 tokens。

## 实验步骤

1. 核验 Qwen3 架构、64 层及 index 引用的 17 个权重分片。
2. 使用 NeelNanda/Pile-10k 的 128×2048 校准数据执行 200 iterations/block 的对称 W3A16/G128 AutoRound。
3. 评测 WikiText-2 test PPL、C4 validation 128×2048 PPL 和六个 lm-eval 任务。
4. 审计有效平均位宽与量化检查点完整性。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-32B，64 decoder layers |
| 量化 | 对称 W3A16/G128，seed 42 |
| 校准 | NeelNanda/Pile-10k，128×2048，200 iterations/block，batch size {protocol['calibration']['batch_size']} |
| PPL | WikiText-2 test；C4 validation 128×2048；sequence length 2048 |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；lm-eval-harness |
| GPU | 物理 GPU {protocol['physical_gpu']}；低显存模式 |

## 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 PPL↓ | {float(wiki['perplexity']):.6f} |
| C4 PPL (128×2048)↓ | {float(c4['perplexity']):.6f} |
{chr(10).join(rows)}
| 六任务宏平均↑ | {100 * float(six['macro_average_accuracy']):.4f}% |
| 实际打包平均位宽 | {float(quality['packed_average_bits']):.6f} bit/parameter |

## 结果文件

- 量化检查点与完整日志：`{root}`
- WikiText-2：`wikitext2_ppl_full.json`
- C4：`c4_ppl_128x2048.json`
- 六任务：`six_tasks_full.json`
- 有效位宽：`effective_bitwidth.json`
- 运行协议：`run_protocol.json`
'''
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(text, encoding="utf-8")
print(f"report={report_path}")
PY
