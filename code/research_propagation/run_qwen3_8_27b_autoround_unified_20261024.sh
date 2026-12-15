#!/usr/bin/env bash
set -Eeuo pipefail

# Args: comma-separated physical GPU IDs, timestamp.
GPU_LIST=${1:?comma-separated physical GPU IDs required}
STAMP=${2:?timestamp required}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SCRIPT_DIR="$PROJECT_ROOT/code/research_propagation"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_8_27b_autoround_unified_seed42_$STAMP"
REPORT="$PROJECT_ROOT/report/qwen3_8_27b_autoround_unified_seed42_${STAMP}_实验报告.md"
MODEL=/data01/home/zukang.xu/.cache/models/Qwen3.8-27B
TEXT_MODEL="$RUNTIME_ROOT/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158"
MANIFEST="$RUNTIME_ROOT/code/research_propagation/configs/data_roles/qwen3_8_27b_unified_roles_seed42_20261024-1945.json"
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
  echo "missing Qwen3.8-27B config, tokenizer, or weight index" >&2
  exit 2
}
[[ -s "$MANIFEST" && -s "$C4_ARROW" ]] || { echo "missing frozen manifest or C4 Arrow" >&2; exit 2; }
[[ ! -e "$AUTOROUND_OUT" ]] || { echo "refusing existing AutoRound output: $AUTOROUND_OUT" >&2; exit 2; }

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export PYTHONPATH="$RUNTIME_ROOT/code:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1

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
text = config.get("text_config", {})
assert config.get("model_type") == "qwen3_5", config.get("model_type")
assert "Qwen3_5ForConditionalGeneration" in config.get("architectures", [])
assert int(text.get("num_hidden_layers", 0)) == 64
assert shards and not missing, {"shards": len(shards), "missing": missing}
payload = json.loads(manifest.read_text())
assert payload.get("seed") == 42
source = payload["roles"]["source_reconstruction"]
assert len(source["windows"]) == 320 and int(source["seqlen"]) == 4096
output.write_text(json.dumps({
    "model": str(model), "model_type": config["model_type"],
    "architectures": config["architectures"], "language_layers": 64,
    "weight_shards": len(shards), "calibration_manifest": str(manifest),
    "calibration_dataset": source["dataset"], "calibration_windows": 320,
    "calibration_seqlen": 4096, "seed": 42,
}, indent=2) + "\n")
PY

[[ -s "$TEXT_MODEL/config.json" && -s "$TEXT_MODEL/language_scope_manifest.json" ]] || {
  echo "missing preconverted Qwen3.8-27B language-only source; prepare it before GPU dispatch" >&2
  exit 2
}
"$PYTHON" - "$TEXT_MODEL" "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

source, manifest = map(Path, sys.argv[1:])
config = json.loads((source / "config.json").read_text())
scope = json.loads((source / "language_scope_manifest.json").read_text())
assert config.get("model_type") == "qwen3_5_text"
assert config.get("architectures") == ["Qwen3_5ForCausalLM"]
assert int(config.get("num_hidden_layers", 0)) == 64
assert scope.get("all_retained_tensor_bytes_equal") is True
assert scope.get("language_tensor_count") == 851
from research_propagation.data_role_manifest import assert_tokenizer_matches, load_manifest
roles = load_manifest(manifest, required_roles=("source_reconstruction",))
assert_tokenizer_matches(roles, source)
PY

"$PYTHON" -u "$SCRIPT_DIR/quantize_autoround_role_manifest_20261021.py" \
  --model "$TEXT_MODEL" --manifest "$MANIFEST" --output-dir "$AUTOROUND_OUT" \
  --device-map "0,1,2,3" --bits 3 --group-size 128 --iters 200 \
  --batch-size 8 --seed 42 --low-gpu-mem-usage --trust-remote-code --force-llm-mode \
  --format auto_round 2>&1 | tee "$RESULT_ROOT/autoround.log"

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
"$PYTHON" - "$CHECKPOINT" <<'PY'
import json
import sys
from pathlib import Path

config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
assert config.get("model_type") == "qwen3_5_text", config.get("model_type")
assert config.get("architectures") == ["Qwen3_5ForCausalLM"], config.get("architectures")
PY
RAW_CHECKPOINT="$CHECKPOINT"
CLEAN_CHECKPOINT="$RESULT_ROOT/autoround_clean"
"$PYTHON" -u "$PROJECT_ROOT/code/public_baselines/clean_autoround_qwen35_checkpoint.py" \
  --source "$RAW_CHECKPOINT" --output "$CLEAN_CHECKPOINT" \
  2>&1 | tee "$RESULT_ROOT/clean_export.log"
CHECKPOINT="$CLEAN_CHECKPOINT"
if [[ ! -s "$CHECKPOINT/config.json" ]] || {
  [[ ! -s "$CHECKPOINT/model.safetensors.index.json" ]] && ! compgen -G "$CHECKPOINT/*.safetensors" >/dev/null
}; then
  echo "cleaned Qwen3.8-27B AutoRound checkpoint is incomplete" >&2
  exit 1
fi
printf '%s\n' "$CHECKPOINT" > "$RESULT_ROOT/checkpoint_path.txt"

"$PYTHON" -u "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$TEXT_MODEL" --method "AutoRound W3A16/G128" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 \
  --packed-model "$CHECKPOINT" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CHECKPOINT" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 \
  --device-map auto --max-memory-per-gpu 24GiB --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$CHECKPOINT" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --device-map auto --max-memory-per-gpu 24GiB \
  --dtype bfloat16 --trust-remote-code 2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

"$PYTHON" -u "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$CHECKPOINT" --model-key qwen3_8_27b_autoround_w3a16g128 \
  --output "$RESULT_ROOT/six_tasks_full.json" --samples-dir "$RESULT_ROOT/six_task_samples" \
  --device cuda:0 --device-map auto --max-memory-per-gpu 24GiB \
  --batch-size 1 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

"$PYTHON" - "$RESULT_ROOT" "$REPORT" "$GPU_LIST" "$STAMP" "$MODEL" "$MANIFEST" "$CHECKPOINT" "$TEXT_MODEL" <<'PY'
import json
import math
import sys
from pathlib import Path

root, report_path = map(Path, sys.argv[1:3])
gpu_list, stamp, source, manifest, checkpoint, text_source = sys.argv[3:]
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((root / "c4_ppl_128x2048.json").read_text())
tasks = json.loads((root / "six_tasks_full.json").read_text())
bits = json.loads((root / "effective_bitwidth.json").read_text())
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
    "status": "complete", "model": source, "anchor": checkpoint,
    "quantization_model": text_source,
    "method": "AutoRound W3A16/G128", "bits": 3, "group_size": 128,
    "seed": 42, "calibration_manifest": manifest,
    "gpu_ids": [int(item) for item in gpu_list.split(",")], "stamp": stamp,
    "wikitext2_test_ppl": float(wiki["perplexity"]),
    "c4_validation_128x2048_ppl": float(c4["perplexity"]),
    "six_task_macro_average": float(tasks["macro_average_accuracy"]),
    "task_metrics": tasks["task_metrics"],
    "algorithmic_effective_bits": float(bits["algorithmic"]["effective_average_bits"]),
    "packed_effective_bits": float(bits["packed_checkpoint"]["effective_average_bits"]),
    "result_root": str(root),
}
(root / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
text = f'''# Qwen3.8-27B AutoRound W3A16/G128 锚点评测

## 实验目的

补齐飞书主表中 Qwen3.8-27B 的完整 AutoRound W3A16/G128 锚点结果，为后续 SPCR 成对实验提供同模型、同协议基线。

## 实验原理

在固定 RedPajama-Data-1T-Sample train 数据角色上完整运行 AutoRound，使用 320 条 4096-token 序列、seed 42 和 200 iterations。测试集仅用于模型冻结后的 WikiText-2、C4 与六项 zero-shot 任务评估。

## 实验步骤

1. 校验 Qwen3.8-27B 的 Qwen3.5 conditional-generation 架构、64层语言模型、权重分片和统一数据角色清单。
2. 在物理 GPU {gpu_list} 上执行对称 W3A16/G128 AutoRound 量化。
3. 审计算法与打包有效位宽；计算 WikiText-2 test、C4 validation 128×2048 PPL。
4. 使用 lm-eval 评测 ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande。
5. 检查指标完整且有限，保存配置、日志、JSON、结果汇总和本报告。

## 实验结果

| 指标 | 结果 |
|---|---:|
| WikiText-2 test PPL↓ | {float(wiki['perplexity']):.6f} |
| C4 validation PPL (128×2048)↓ | {float(c4['perplexity']):.6f} |
{chr(10).join(rows)}
| 六任务宏平均↑ | {100 * float(tasks['macro_average_accuracy']):.4f}% |
| 算法有效位宽(bit/param) | {summary['algorithmic_effective_bits']:.4f} |
| 打包有效位宽(bit/param) | {summary['packed_effective_bits']:.4f} |

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3.8-27B BF16 源模型；无损抽取 64 层 Qwen3.5 语言 backbone 后运行 AutoRound；视觉/MTP 权重不纳入语言模型锚点 |
| 量化 | AutoRound，W3A16/G128，对称，200 iterations |
| 校准角色 | RedPajama-Data-1T-Sample train，320×4096，seed=42；清单 `{manifest}` |
| 评测 | WikiText-2 test、C4 validation 128×2048；lm-eval六任务 |
| 评测工具 | `evaluate_ppl.py`、`evaluate_six_tasks.py`（lm-eval）、`audit_effective_bitwidth.py` |
| GPU | 物理 GPU {gpu_list}；量化 device map 覆盖全部分配卡 |
| 运行时间戳 | {stamp} |
| 源模型 | `{source}` |
| 无损语言模型抽取 | `{text_source}`；tensor-level SHA256 收据 `{text_source}/language_scope_manifest.json` |
| AutoRound checkpoint | `{checkpoint}` |
| 结果目录 | `{root}` |
'''
report_path.write_text(text, encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

printf 'status=complete\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$RESULT_ROOT" "$REPORT" > "$RESULT_ROOT/COMPLETED.txt"
rm -f "$RESULT_ROOT/RUNNING.txt"
