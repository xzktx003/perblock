#!/usr/bin/env bash
set -Eeuo pipefail

GPU_LIST=${1:?comma-separated physical GPU IDs required}
STAMP=${2:?timestamp required}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SCRIPT_DIR="$PROJECT_ROOT/code/research_propagation"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/llama31_70b_instruct_bf16_source_reference_$STAMP"
REPORT="$PROJECT_ROOT/report/llama31_70b_instruct_bf16_source_reference_${STAMP}_实验报告.md"
MODEL=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
MAX_MEMORY_PER_GPU=${LLAMA70_MAX_MEMORY_PER_GPU:-28GiB}
PPL_REFERENCE_ROOT=${LLAMA70_PPL_REFERENCE_ROOT:-}
PPL_PROVENANCE="computed in this run"
IFEVAL_REFERENCE_RESULT=${LLAMA70_IFEVAL_REFERENCE_RESULT:-}
IFEVAL_PROVENANCE="computed in this run"

mkdir -p "$RESULT_ROOT"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$RESULT_ROOT/FAILED.txt"
  exit "$status"
}
trap on_error ERR
[[ ! -e "$REPORT" ]] || { echo "refusing existing report: $REPORT" >&2; exit 2; }
[[ -s "$MODEL/config.json" && -s "$MODEL/tokenizer.json" && -s "$MODEL/model.safetensors.index.json" && -s "$C4_ARROW" ]] || {
  echo "missing Llama3.1-70B config/tokenizer/weight index or C4 Arrow" >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

"$PYTHON" - "$MODEL" <<'PY' > "$RESULT_ROOT/source_identity.json"
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (root / name).is_file()]
assert config.get("model_type") == "llama", config.get("model_type")
assert "LlamaForCausalLM" in config.get("architectures", [])
assert int(config.get("num_hidden_layers", 0)) == 80
assert shards and not missing, {"shards": len(shards), "missing": missing}
print(json.dumps({"model": str(root), "model_type": config["model_type"],
                  "architectures": config["architectures"], "layers": 80,
                  "weight_shards": len(shards), "dtype": "bfloat16"}, indent=2))
PY

if [[ -n "$PPL_REFERENCE_ROOT" ]]; then
  [[ -s "$PPL_REFERENCE_ROOT/wikitext2_ppl_full.json" && -s "$PPL_REFERENCE_ROOT/c4_ppl_128x2048.json" ]] || {
    echo "missing reusable Llama70 PPL reference files: $PPL_REFERENCE_ROOT" >&2
    exit 2
  }
  "$PYTHON" - "$MODEL" "$PPL_REFERENCE_ROOT" <<'PY'
import json
import math
import sys
from pathlib import Path
model, root = Path(sys.argv[1]), Path(sys.argv[2])
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
expected = (
    (wiki, "wikitext-2-raw-v1:test", 141, 288627),
    (c4, "allenai/c4:validation", 128, 262016),
)
for payload, dataset, segments, tokens in expected:
    assert payload.get("model") == str(model), payload.get("model")
    assert payload.get("dataset") == dataset, payload.get("dataset")
    assert int(payload.get("seqlen", 0)) == 2048, payload.get("seqlen")
    assert int(payload.get("segments", 0)) == segments, payload.get("segments")
    assert int(payload.get("tokens", 0)) == tokens, payload.get("tokens")
    value = float(payload.get("perplexity", "nan"))
    assert math.isfinite(value) and value > 0, value
PY
  cp "$PPL_REFERENCE_ROOT/wikitext2_ppl_full.json" "$RESULT_ROOT/wikitext2_ppl_full.json"
  cp "$PPL_REFERENCE_ROOT/c4_ppl_128x2048.json" "$RESULT_ROOT/c4_ppl_128x2048.json"
  PPL_PROVENANCE="reused from $PPL_REFERENCE_ROOT"
else
  "$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$MODEL" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 \
    --device cuda:0 --device-map auto --max-memory-per-gpu "$MAX_MEMORY_PER_GPU" --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

  "$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$MODEL" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
    --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 --seqlen 2048 \
    --device cuda:0 --device-map auto --max-memory-per-gpu "$MAX_MEMORY_PER_GPU" --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/c4_ppl.log"
fi

"$PYTHON" -u "$SCRIPT_DIR/evaluate_llama8_tasks.py" \
  --model "$MODEL" --model-key llama31_70b_instruct_bf16_source \
  --output "$RESULT_ROOT/eight_tasks_full.json" \
  --device cuda:0 --device-map auto --max-memory-per-gpu "$MAX_MEMORY_PER_GPU" \
  --batch-size 1 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/eight_tasks.log"

if [[ -n "$IFEVAL_REFERENCE_RESULT" && -s "$IFEVAL_REFERENCE_RESULT" ]]; then
  "$PYTHON" - "$MODEL" "$IFEVAL_REFERENCE_RESULT" "$SCRIPT_DIR" <<'PY'
import json
import sys
from pathlib import Path

model, result_path, script_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(script_dir))
from evaluate_ifeval_lm_eval_cached_20261023 import _checkpoint_fingerprint

payload = json.loads(result_path.read_text(encoding="utf-8"))
generation = payload.get("generation") or {}
current_fingerprint, _ = _checkpoint_fingerprint(model)
assert payload.get("model") == str(model.resolve()), payload.get("model")
assert payload.get("task") == "ifeval" and payload.get("complete") is True
assert payload.get("lm_eval_version") == "0.4.4"
assert payload.get("protocol_version") == "ifeval_explicit_chat_template_v2"
assert int(payload.get("num_prompts", 0)) == 541
assert payload.get("checkpoint_fingerprint") == current_fingerprint
assert generation.get("enable_thinking") is None
assert generation.get("think_end_token") is None
assert generation.get("chat_template_control_applied") is False
assert generation.get("think_trace_filter_applied") is False
samples = result_path.with_name(f"{result_path.stem}_samples.jsonl")
assert len(samples.read_text(encoding="utf-8").splitlines()) == 541
PY
  cp "$IFEVAL_REFERENCE_RESULT" "$RESULT_ROOT/ifeval.json"
  cp "${IFEVAL_REFERENCE_RESULT%.json}_samples.jsonl" "$RESULT_ROOT/ifeval_samples.jsonl"
  IFEVAL_PROVENANCE="reused current-protocol result from $IFEVAL_REFERENCE_RESULT"
else
  if [[ -n "$IFEVAL_REFERENCE_RESULT" ]]; then
    printf 'reused IFEval result was unavailable; computing it in this run: %s\n' \
      "$IFEVAL_REFERENCE_RESULT" | tee "$RESULT_ROOT/ifeval_reference_fallback.log"
  fi
  "$PYTHON" -u "$SCRIPT_DIR/evaluate_ifeval_lm_eval_cached_20261023.py" \
    --model "$MODEL" --model-key llama31_70b_instruct_bf16_source \
    --condition "Llama3.1-70B-Instruct BF16 source" \
    --output "$RESULT_ROOT/ifeval.json" \
    --device cuda:0 --device-map auto --max-memory-per-gpu "$MAX_MEMORY_PER_GPU" \
    --batch-size 1 --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/ifeval.log"
fi

"$PYTHON" - "$RESULT_ROOT" "$REPORT" "$GPU_LIST" "$STAMP" "$MAX_MEMORY_PER_GPU" "$PPL_PROVENANCE" "$IFEVAL_PROVENANCE" <<'PY'
import json
import math
import sys
from pathlib import Path
root, report_path = map(Path, sys.argv[1:3])
gpu_list, stamp, max_memory_per_gpu, ppl_provenance, ifeval_provenance = sys.argv[3:8]
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
tasks = json.loads((root / "eight_tasks_full.json").read_text())
ifeval = json.loads((root / "ifeval.json").read_text())
assert tasks.get("complete") is True and int(tasks.get("completed_tasks", 0)) == 8
assert ifeval.get("complete") is True
for name, value in (("WikiText-2", wiki.get("perplexity")), ("C4", c4.get("perplexity"))):
    assert value is not None and math.isfinite(float(value)), (name, value)
labels = {
    "arc_challenge": "ARC-Challenge (acc_norm)", "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)", "lambada_openai": "LAMBADA (acc)",
    "piqa": "PIQA (acc)", "boolq": "BoolQ (acc)", "mmlu": "MMLU (acc)",
    "winogrande": "WinoGrande (acc)",
}
rows = [f"| {label} | {100 * float(tasks['task_metrics'][key]['primary_score']):.4f}% |"
        for key, label in labels.items()]
summary = {
    "status": "complete", "model": "/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF",
    "precision": "bfloat16", "gpu_ids": [int(item) for item in gpu_list.split(",")],
    "max_memory_per_gpu": max_memory_per_gpu, "stamp": stamp,
    "ppl_provenance": ppl_provenance,
    "ifeval_provenance": ifeval_provenance,
    "wikitext2_test_ppl": float(wiki["perplexity"]),
    "c4_validation_128x2048_ppl": float(c4["perplexity"]),
    "eight_task_macro_average": float(tasks["macro_average_accuracy"]),
    "task_metrics": tasks["task_metrics"], "ifeval_metrics": ifeval["metrics"],
    "ifeval_table_score_percent": float(ifeval["table_score_percent"]),
    "result_root": str(root),
}
(root / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
text = f'''# Llama3.1-70B-Instruct BF16 源模型参考评测

## 实验目的

补齐主表中 Llama3.1-70B-Instruct 未量化源模型参考结果，包括八项语言理解准确率和单列的 IFEval，为其 AutoRound 锚点与 SPCR 配对提供源模型基准。

## 实验原理

直接加载 Llama3.1-70B-Instruct BF16 原始权重，不做量化、微调或候选块替换。PPL 使用2048 token序列，C4固定validation的128段。八项准确率采用lm-eval zero-shot；IFEval使用官方任务、缓存数据与模型自带chat template。

## 实验步骤

1. 核验Llama模型类型、80层结构、tokenizer和权重索引引用的全部分片。
2. 等调度器确认指定GPU和进程名额后，用BF16和device_map=auto在物理GPU {gpu_list} 上加载源模型，每卡显存上限{max_memory_per_gpu}。
3. 复用已通过完整性校验的WikiText-2与C4 PPL参考结果（{ppl_provenance}），避免重跑已填入主表的指标。
4. 评测八项zero-shot准确率；IFEval使用本轮已通过当前协议校验的结果，避免重复生成（{ifeval_provenance}）。
5. 检查八项任务、IFEval及两个PPL结果均有效，保存JSON、日志、汇总和本报告。

## 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 test PPL↓ | {float(wiki['perplexity']):.6f} |
| C4 validation PPL (128×2048)↓ | {float(c4['perplexity']):.6f} |
{chr(10).join(rows)}
| 八任务宏平均↑ | {100 * float(tasks['macro_average_accuracy']):.4f}% |
| IFEval prompt-level strict accuracy↑ | {float(ifeval['table_score_percent']):.4f}% |
| PPL来源 | {ppl_provenance} |
| IFEval来源 | {ifeval_provenance} |

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Llama3.1-70B-Instruct BF16源模型，80层 |
| PPL | WikiText-2 test；C4 validation 128×2048；sequence length 2048 |
| 任务准确率 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、BoolQ、MMLU、WinoGrande；lm-eval zero-shot |
| lm-evaluation-harness | {tasks['lm_eval_version']} |
| 指令跟随 | IFEval官方任务；apply_chat_template=true；prompt-level strict accuracy单列 |
| GPU | 物理GPU {gpu_list}；每卡显存上限{max_memory_per_gpu} |
| 运行时间戳 | {stamp} |
| PPL来源 | {ppl_provenance} |
| IFEval来源 | {ifeval_provenance} |
| 结果文件 | {root} |
'''
report_path.write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

printf 'status=complete\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$RESULT_ROOT" "$REPORT" > "$RESULT_ROOT/COMPLETED.txt"
