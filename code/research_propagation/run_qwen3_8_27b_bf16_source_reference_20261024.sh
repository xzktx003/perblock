#!/usr/bin/env bash
set -Eeuo pipefail

GPU_LIST=${1:?comma-separated physical GPU IDs required}
STAMP=${2:?timestamp required}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SCRIPT_DIR="$PROJECT_ROOT/code/research_propagation"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_8_27b_bf16_source_reference_$STAMP"
REPORT="$PROJECT_ROOT/report/qwen3_8_27b_bf16_source_reference_${STAMP}_实验报告.md"
MODEL=/data01/home/zukang.xu/.cache/models/Qwen3.8-27B
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

mkdir -p "$RESULT_ROOT"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$RESULT_ROOT/FAILED.txt"
  exit "$status"
}
trap on_error ERR
[[ ! -e "$REPORT" ]] || { echo "refusing existing report: $REPORT" >&2; exit 2; }
[[ -s "$MODEL/config.json" && -s "$MODEL/tokenizer.json" && -s "$C4_ARROW" ]] || {
  echo "missing Qwen3.8 model config/tokenizer or C4 Arrow input" >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

"$PYTHON" - "$MODEL" <<'PY' > "$RESULT_ROOT/source_identity.json"
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
assert config.get("model_type") == "qwen3_5", config.get("model_type")
assert "Qwen3_5ForConditionalGeneration" in config.get("architectures", [])
index_path = root / "model.safetensors.index.json"
if index_path.is_file():
    index = json.loads(index_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    missing = [name for name in shards if not (root / name).is_file()]
else:
    shards = sorted(path.name for path in root.glob("*.safetensors"))
    missing = []
assert shards and not missing, {"shards": len(shards), "missing": missing}
text_config = config.get("text_config", {})
layers = config.get("num_hidden_layers", text_config.get("num_hidden_layers"))
print(json.dumps({"model": str(root), "model_type": config["model_type"],
                  "architectures": config["architectures"], "layers": layers,
                  "weight_shards": len(shards), "dtype": "bfloat16"}, indent=2))
PY

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 \
  --device cuda:0 --device-map auto --max-memory-per-gpu 24GiB --dtype bfloat16 \
  --trust-remote-code 2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 --seqlen 2048 \
  --device cuda:0 --device-map auto --max-memory-per-gpu 24GiB --dtype bfloat16 \
  --trust-remote-code 2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL" --model-key qwen3_8_27b_bf16_source \
  --output "$RESULT_ROOT/six_tasks_full.json" --samples-dir "$RESULT_ROOT/six_task_samples" \
  --device cuda:0 --device-map auto --max-memory-per-gpu 24GiB \
  --batch-size 1 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

"$PYTHON" - "$RESULT_ROOT" "$REPORT" "$GPU_LIST" "$STAMP" <<'PY'
import json
import math
import sys
from pathlib import Path
root, report_path = map(Path, sys.argv[1:3])
gpu_list, stamp = sys.argv[3:5]
identity = json.loads((root / "source_identity.json").read_text())
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
tasks = json.loads((root / "six_tasks_full.json").read_text())
assert tasks.get("complete") is True and int(tasks.get("completed_tasks", 0)) == 6
for name, value in (("WikiText-2", wiki.get("perplexity")), ("C4", c4.get("perplexity"))):
    assert value is not None and math.isfinite(float(value)), (name, value)
labels = {
    "arc_challenge": "ARC-Challenge (acc_norm)", "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)", "lambada_openai": "LAMBADA (acc)",
    "piqa": "PIQA (acc)", "winogrande": "WinoGrande (acc)",
}
rows = [f"| {label} | {100 * float(tasks['task_metrics'][key]['primary_score']):.4f}% |"
        for key, label in labels.items()]
summary = {
    "status": "complete", "model": str(identity["model"]), "precision": "bfloat16",
    "gpu_ids": [int(item) for item in gpu_list.split(",")], "stamp": stamp,
    "wikitext2_test_ppl": float(wiki["perplexity"]),
    "c4_validation_128x2048_ppl": float(c4["perplexity"]),
    "six_task_macro_average": float(tasks["macro_average_accuracy"]),
    "task_metrics": tasks["task_metrics"], "result_root": str(root),
}
(root / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
text = f'''# Qwen3.8-27B BF16 源模型参考评测

## 实验目的

补齐主表中 Qwen3.8-27B 未量化源模型参考行，为同模型 AutoRound 锚点和 SPCR 配对提供基准。

## 实验原理

直接加载 Qwen3.8-27B BF16 原始权重，不做量化、微调或候选块替换。使用仓库 Qwen3.5 混合架构加载适配器，以相同的 2048-token PPL 和六任务 zero-shot 协议评估源模型。

## 实验步骤

1. 校验模型为 Qwen3.5 conditional-generation 架构，并检查 tokenizer 与权重分片。
2. 使用 Transformers device_map=auto 在物理 GPU {gpu_list} 上以 BF16 加载。
3. 评测 WikiText-2 test PPL、C4 validation 128×2048 PPL 和 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande。
4. 检查六项任务完整、PPL 有限，保存结构化结果及本报告。

## 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 test PPL↓ | {float(wiki['perplexity']):.6f} |
| C4 validation PPL (128×2048)↓ | {float(c4['perplexity']):.6f} |
{chr(10).join(rows)}
| 六任务宏平均↑ | {100 * float(tasks['macro_average_accuracy']):.4f}% |

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3.8-27B BF16 源模型 |
| 架构 | {identity['architectures'][0]}；加载器 qwen35_loader.py |
| PPL | WikiText-2 test；C4 validation 128×2048；sequence length 2048 |
| 准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande；lm-eval zero-shot |
| GPU | 物理 GPU {gpu_list}；每卡显存上限 24 GiB |
| 运行时间戳 | {stamp} |
| 结果文件 | {root} |
'''
report_path.write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

printf 'status=complete\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$RESULT_ROOT" "$REPORT" > "$RESULT_ROOT/COMPLETED.txt"
