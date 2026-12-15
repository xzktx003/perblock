#!/usr/bin/env bash
set -Eeuo pipefail

# Args: comma-separated physical GPU IDs (6 or 8), timestamp.
GPU_LIST=${1:?comma-separated physical GPU IDs required}
STAMP=${2:?timestamp required}
IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
if (( ${#GPU_IDS[@]} != 6 && ${#GPU_IDS[@]} != 8 )) || [[ "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
  echo "provide six or eight distinct physical GPU IDs" >&2
  exit 2
fi
if [[ $(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l) -ne 6 ]]; then
  echo "GPU IDs must be unique" >&2
  exit 2
fi
for gpu in "${GPU_IDS[@]}"; do
  case "$gpu" in 0|1|2|3|4|5|6|7) ;; *) echo "GPU $gpu is outside server-28's 0..7 allocation" >&2; exit 2 ;; esac
done
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SCRIPT_DIR="$PROJECT_ROOT/code/research_propagation"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/llama31_70b_instruct_autoround_unified_seed42_$STAMP"
REPORT="$PROJECT_ROOT/report/llama31_70b_instruct_autoround_unified_seed42_${STAMP}_实验报告.md"
MODEL=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF
MANIFEST="$RUNTIME_ROOT/code/research_propagation/configs/data_roles/llama31_70b_instruct_unified_roles_seed42_20261024-1945.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
AUTOROUND_OUT="$RESULT_ROOT/autoround"

mkdir -p "$RESULT_ROOT"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$RESULT_ROOT/FAILED.txt"
  exit "$status"
}
trap on_error ERR
[[ ! -e "$REPORT" ]] || { echo "refusing existing report: $REPORT" >&2; exit 2; }
[[ -s "$MODEL/config.json" && -s "$MODEL/tokenizer.json" && -s "$MODEL/model.safetensors.index.json" ]] || {
  echo "missing Llama3.1-70B config, tokenizer, or weight index" >&2
  exit 2
}
[[ -s "$MANIFEST" && -s "$C4_ARROW" ]] || { echo "missing frozen manifest or C4 Arrow" >&2; exit 2; }
[[ ! -e "$AUTOROUND_OUT" ]] || { echo "refusing existing AutoRound output: $AUTOROUND_OUT" >&2; exit 2; }

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export PERBLOCK_LM_EVAL_BOOTSTRAP_WORKERS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1

mkdir -p "$RESULT_ROOT"
printf 'status=running\nmodel=%s\ngpu_ids=%s\nmanifest=%s\nstarted_at=%s\n' \
  "$MODEL" "$GPU_LIST" "$MANIFEST" "$(date --iso-8601=seconds)" > "$RESULT_ROOT/RUNNING.txt"

"$PYTHON" - "$MODEL" "$MANIFEST" "$RESULT_ROOT/source_identity.json" <<'PY'
import json
import sys
from pathlib import Path

model, manifest, output = map(Path, sys.argv[1:])
config = json.loads((model / "config.json").read_text())
index = json.loads((model / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (model / name).is_file()]
assert config.get("model_type") == "llama", config.get("model_type")
assert "LlamaForCausalLM" in config.get("architectures", [])
assert int(config.get("num_hidden_layers", 0)) == 80
assert shards and not missing, {"shards": len(shards), "missing": missing}
payload = json.loads(manifest.read_text())
assert payload.get("seed") == 42
source = payload["roles"]["source_reconstruction"]
assert len(source["windows"]) == 320 and int(source["seqlen"]) == 4096
output.write_text(json.dumps({
    "model": str(model), "model_type": config["model_type"],
    "architectures": config["architectures"], "layers": 80,
    "weight_shards": len(shards), "calibration_manifest": str(manifest),
    "calibration_dataset": source["dataset"], "calibration_windows": 320,
    "calibration_seqlen": 4096, "seed": 42,
}, indent=2) + "\n")
PY

"$PYTHON" -u "$SCRIPT_DIR/quantize_autoround_role_manifest_20261021.py" \
  --model "$MODEL" --manifest "$MANIFEST" --output-dir "$AUTOROUND_OUT" \
  --device-map "$GPU_LIST" --bits 3 --group-size 128 \
  --iters 200 --batch-size 8 --seed 42 --low-gpu-mem-usage \
  --trust-remote-code --format auto_round 2>&1 | tee "$RESULT_ROOT/autoround.log"

CHECKPOINT=$("$PYTHON" - "$AUTOROUND_OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
configs = sorted(root.glob("run_config_*.json"))
assert len(configs) == 1, configs
config = json.loads(configs[0].read_text())
assert config.get("status") == "complete", config
folders = config.get("output_folders") or [str(root / "checkpoint")]
for folder in folders:
    path = Path(folder)
    if (path / "config.json").is_file():
        print(path)
        break
else:
    fallback = root / "checkpoint"
    assert (fallback / "config.json").is_file(), folders
    print(fallback)
PY
)
[[ -s "$CHECKPOINT/config.json" ]] || { echo "AutoRound checkpoint is incomplete: $CHECKPOINT" >&2; exit 1; }
printf '%s\n' "$CHECKPOINT" > "$RESULT_ROOT/checkpoint_path.txt"

"$PYTHON" -u "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method "AutoRound W3A16/G128" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 \
  --packed-model "$CHECKPOINT" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CHECKPOINT" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 \
  --device-map auto --max-memory-per-gpu 20GiB --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CHECKPOINT" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --device-map auto --max-memory-per-gpu 20GiB \
  --dtype bfloat16 2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_llama8_tasks.py" \
  --model "$CHECKPOINT" --model-key llama31_70b_instruct_autoround_w3a16g128 \
  --output "$RESULT_ROOT/eight_tasks_full.json" --device cuda:0 \
  --device-map auto --max-memory-per-gpu 20GiB --batch-size 1 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/eight_tasks.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ifeval_lm_eval_cached_20261023.py" \
  --model "$CHECKPOINT" --model-key llama31_70b_instruct_autoround_w3a16g128 \
  --condition "Llama3.1-70B-Instruct AutoRound W3A16/G128" \
  --output "$RESULT_ROOT/ifeval.json" --device cuda:0 --device-map auto \
  --max-memory-per-gpu 20GiB --batch-size 1 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ifeval.log"

"$PYTHON" - "$RESULT_ROOT" "$REPORT" "$GPU_LIST" "$STAMP" "$MODEL" "$MANIFEST" "$CHECKPOINT" <<'PY'
import json
import math
import sys
from pathlib import Path

root, report_path = map(Path, sys.argv[1:3])
gpu_list, stamp, source, manifest, checkpoint = sys.argv[3:]
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
tasks = json.loads((root / "eight_tasks_full.json").read_text())
ifeval = json.loads((root / "ifeval.json").read_text())
bits = json.loads((root / "effective_bitwidth.json").read_text())
assert tasks.get("complete") is True and int(tasks.get("completed_tasks", 0)) == 8
assert ifeval.get("complete") is True
for name, value in (("WikiText-2", wiki.get("perplexity")), ("C4", c4.get("perplexity"))):
    assert value is not None and math.isfinite(float(value)), (name, value)
labels = {
    "arc_challenge": "ARC-Challenge (acc_norm)", "arc_easy": "ARC-Easy (acc_norm)",
    "hellaswag": "HellaSwag (acc_norm)", "lambada_openai": "LAMBADA (acc)",
    "piqa": "PIQA (acc)", "boolq": "BoolQ (acc)",
    "mmlu": "MMLU (acc)", "winogrande": "WinoGrande (acc)",
}
rows = [f"| {label} | {100 * float(tasks['task_metrics'][key]['primary_score']):.4f}% |"
        for key, label in labels.items()]
summary = {
    "status": "complete", "model": source, "anchor": checkpoint,
    "method": "AutoRound W3A16/G128", "bits": 3, "group_size": 128,
    "seed": 42, "calibration_manifest": manifest,
    "gpu_ids": [int(item) for item in gpu_list.split(",")], "stamp": stamp,
    "wikitext2_test_ppl": float(wiki["perplexity"]),
    "c4_validation_128x2048_ppl": float(c4["perplexity"]),
    "eight_task_macro_average": float(tasks["macro_average_accuracy"]),
    "task_metrics": tasks["task_metrics"],
    "ifeval_table_score_percent": float(ifeval["table_score_percent"]),
    "algorithmic_effective_bits": float(bits["algorithmic"]["effective_average_bits"]),
    "packed_effective_bits": float(bits["packed_checkpoint"]["effective_average_bits"]),
    "result_root": str(root),
}
(root / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
text = f'''# Llama3.1-70B-Instruct AutoRound W3A16/G128 锚点评测

## 实验目的

补齐飞书主表中 Llama3.1-70B-Instruct 的完整 AutoRound W3A16/G128 量化锚点结果，为后续 SPCR 成对实验提供同模型、同协议基线。

## 实验原理

在固定 RedPajama-Data-1T-Sample train 数据角色上完整执行 AutoRound，而非抽取少数 block 或以快速RTN替代。AutoRound 以 320 条 4096-token 序列、seed 42、200 iterations 生成对称 W3/G128 锚点；测试集只用于模型冻结后的 WikiText-2、C4、八项 zero-shot 任务及 IFEval 评测。

## 实验步骤

1. 校验 Llama3.1-70B-Instruct 架构、80层权重分片和统一数据角色清单。
2. 在物理 GPU {gpu_list} 上完整运行 AutoRound W3A16/G128，记录量化配置及输出检查点。
3. 审计逻辑与打包有效位宽；计算 WikiText-2 test、C4 validation 128×2048 PPL。
4. 使用 lm-eval 运行 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、BoolQ、MMLU、WinoGrande，并单列 IFEval。
5. 检查全部指标完整且有限，保存配置、日志、JSON、结果汇总和本报告。

## 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 test PPL↓ | {float(wiki['perplexity']):.6f} |
| C4 validation PPL (128×2048)↓ | {float(c4['perplexity']):.6f} |
{chr(10).join(rows)}
| 八任务宏平均↑ | {100 * float(tasks['macro_average_accuracy']):.4f}% |
| IFEval prompt-level strict accuracy↑ | {float(ifeval['table_score_percent']):.4f}% |
| 算法有效位宽(bit/param) | {summary['algorithmic_effective_bits']:.4f} |
| 打包有效位宽(bit/param) | {summary['packed_effective_bits']:.4f} |

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Llama3.1-70B-Instruct BF16 源模型；80层 |
| 量化 | AutoRound，W3A16/G128，对称，200 iterations |
| 校准角色 | RedPajama-Data-1T-Sample train，320×4096，seed=42；清单 `{manifest}` |
| 评测 | WikiText-2 test、C4 validation 128×2048；lm-eval八任务；IFEval单列 |
| lm-evaluation-harness | {tasks['lm_eval_version']} |
| GPU | 物理 GPU {gpu_list}；量化 device map 覆盖 {len(gpu_list.split(','))} 张分配卡 |
| 运行时间戳 | {stamp} |
| 源模型 | `{source}` |
| AutoRound checkpoint | `{checkpoint}` |
| 结果目录 | `{root}` |
'''
report_path.write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

printf 'status=complete\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$RESULT_ROOT" "$REPORT" > "$RESULT_ROOT/COMPLETED.txt"
rm -f "$RESULT_ROOT/RUNNING.txt"
