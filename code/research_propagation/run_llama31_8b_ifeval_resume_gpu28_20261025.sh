#!/usr/bin/env bash
set -Eeuo pipefail

# Resume the Llama3.1-8B-Instruct IFEval trio after moving the slow rows to a
# persistently underused GPU. Reuse the already complete floating-source row.
GPU=${1:?physical GPU index required}
STAMP=${2:?timestamp required}
SOURCE_ROOT=${3:?completed source output directory required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be 0..7" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/llama31_8b_ifeval_after_table3_20261024"
OUT_ROOT="$RESULT_ROOT/llama31_8b_ifeval_parallel_resume_${STAMP}"
IFEVAL_SCRIPT="$PROJECT_ROOT/code/research_propagation/evaluate_ifeval_lm_eval_cached_20261023.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

BASE_MODEL=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-8B-Instruct
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
SPCR="$PROJECT_ROOT/code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"
SOURCE_JSON="$SOURCE_ROOT/llama31_8b_float_source.json"

mkdir -p "$OUT_ROOT" "$QUEUE_ROOT"
[[ ! -e "$OUT_ROOT/COMPLETED.txt" ]] || { echo "refusing existing output: $OUT_ROOT" >&2; exit 2; }
[[ ! -s "$QUEUE_ROOT/COMPLETED.txt" ]] || { echo "Llama31 IFEval queue already complete" >&2; exit 2; }
for path in "$IFEVAL_SCRIPT" "$BASE_MODEL/config.json" "$BASE_MODEL/tokenizer_config.json" \
            "$ANCHOR/config.json" "$ANCHOR/tokenizer_config.json" \
            "$SPCR/config.json" "$SPCR/tokenizer_config.json" "$SOURCE_JSON"; do
  [[ -s "$path" ]] || { echo "missing IFEval input: $path" >&2; exit 2; }
done

"$PYTHON" - "$SOURCE_JSON" <<'PY'
import json
import sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("complete") is not True or payload.get("num_prompts") != 541:
    raise SystemExit("source IFEval result is not a complete 541-prompt result")
PY

cp "$SOURCE_JSON" "$OUT_ROOT/llama31_8b_float_source.json"
if [[ -s "$SOURCE_ROOT/llama31_8b_float_source_samples.jsonl" ]]; then
  cp "$SOURCE_ROOT/llama31_8b_float_source_samples.jsonl" "$OUT_ROOT/llama31_8b_float_source_samples.jsonl"
fi

cat > "$OUT_ROOT/config.txt" <<EOF
model=Llama3.1-8B-Instruct
task=lm-eval IFEval official task
prompts=541
num_fewshot=0
batch_size=1
max_gen_toks=task configuration default (result receipt field is null)
dtype=bfloat16
source_evaluation_gpu=3 (reused complete 541-prompt result)
anchor_evaluation_gpu=$GPU
spcr_evaluation_gpu=$GPU
source_result=$SOURCE_JSON
anchor=$ANCHOR
spcr=$SPCR
started_at=$(date --iso-8601=seconds)
EOF
cat > "$OUT_ROOT/REBALANCE.txt" <<EOF
reason=GPU6 had 0% SM utilization in eight consecutive samples while the old anchor row on GPU3 was at 31/541.
source_result_reused=$SOURCE_JSON
old_output_root=$SOURCE_ROOT
old_anchor_partial_requests=31/541
new_gpu=$GPU
rebalanced_at=$(date --iso-8601=seconds)
EOF
printf 'status=running\noutput_root=%s\ngpu=%s\nstamp=%s\nsource_reused_from=%s\n' \
  "$OUT_ROOT" "$GPU" "$STAMP" "$SOURCE_ROOT" > "$QUEUE_ROOT/MANUAL_DISPATCHED.txt"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\noutput_root=%s\n' \
    "$status" "$(date --iso-8601=seconds)" "$OUT_ROOT" > "$OUT_ROOT/FAILED.txt"
  printf 'status=failed\nfailed_output_root=%s\nfailed_at=%s\n' \
    "$OUT_ROOT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/MANUAL_DISPATCHED.txt"
  exit "$status"
}
trap on_error ERR

run_ifeval() {
  local model_key=$1 condition=$2 model=$3
  "$PYTHON" -u "$IFEVAL_SCRIPT" \
    --model "$model" --model-key "$model_key" --condition "$condition" \
    --output "$OUT_ROOT/$model_key.json" --batch-size 1 --dtype bfloat16 \
    --device cuda:0 --trust-remote-code \
    > "$OUT_ROOT/$model_key.stdout.log" 2> "$OUT_ROOT/$model_key.stderr.log"
  "$PYTHON" - "$OUT_ROOT/$model_key.json" <<'PY'
import json
import sys
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("complete") is not True or payload.get("num_prompts") != 541:
    raise SystemExit(f"incomplete IFEval result: {sys.argv[1]}")
PY
}

run_ifeval llama31_8b_autoround_anchor "Llama3.1-8B-Instruct AutoRound 锚点" "$ANCHOR"
run_ifeval llama31_8b_spcr_e15 "Llama3.1-8B-Instruct SPCR E15" "$SPCR"

"$PYTHON" - "$OUT_ROOT" "$PROJECT_ROOT/report/llama31_8b_ifeval_gpu_rebalance_${STAMP}_实验报告.md" "$GPU" <<'PY'
import json
import sys
from pathlib import Path

root, report_path = Path(sys.argv[1]), Path(sys.argv[2])
gpu = sys.argv[3]
keys = ("llama31_8b_float_source", "llama31_8b_autoround_anchor", "llama31_8b_spcr_e15")
rows = [
    "# Llama3.1-8B-Instruct IFEval 重排评测报告", "",
    "## 实验目的", "",
    "补齐Llama3.1-8B-Instruct浮点源、AutoRound锚点和SPCR E15在官方IFEval任务上的配对结果；将剩余评测移到低占用GPU并复用已完成的源模型结果。", "",
    "## 实验原理", "",
    "使用lm-eval-harness官方IFEval任务，对541条指令约束样本进行零样本生成与规则判定。主表指标为prompt-level strict accuracy；同时保留instruction-level strict及两项loose accuracy。", "",
    "## 实验步骤", "",
    "1. 复用已完成的浮点源模型541条结果，不重跑该条件。",
    "2. 在GPU" + gpu + "上完成AutoRound锚点评测。",
    "3. 在相同配置下完成SPCR E15评测并验证541条完整收据。",
    "4. 汇总三种条件的官方任务指标并归档逐样本日志。", "",
    "## 实验配置", "",
    "| 项目 | 配置 |", "|---|---|",
    "| 模型 | Llama3.1-8B-Instruct；浮点源、AutoRound W3A16/G128、SPCR E15 |",
    "| 数据集 | lm-eval IFEval，541条，zero-shot |",
    "| 生成 | batch=1；BF16；官方chat template；生成参数按IFEval任务配置（精确值见结果JSON回执） |",
    "| 工具 | lm-eval-harness（版本见结果JSON回执）；本地缓存数据与权重 |",
    "| 硬件 | NVIDIA A100-SXM4-80GB；源模型原结果在GPU3，锚点/SPCR在GPU" + gpu + " |", "",
    "## 实验结果", "",
    "| 条件 | Prompt strict (%) | Instruction strict (%) | Prompt loose (%) | Instruction loose (%) |", "|---|---:|---:|---:|---:|",
]
for key in keys:
    p = json.loads((root / f"{key}.json").read_text(encoding="utf-8"))
    m = p["metrics"]
    rows.append("| " + key + " | " + " | ".join(f"{100*float(m[k]):.4f}" for k in (
        "prompt_level_strict_acc,none", "inst_level_strict_acc,none",
        "prompt_level_loose_acc,none", "inst_level_loose_acc,none")) + " |")
rows += ["", "## 结果文件", "", f"- 输出目录：`{root}`", "- 每个条件的JSON收据及逐样本日志均保留在输出目录。", ""]
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text("\n".join(rows), encoding="utf-8")
PY

printf 'status=complete\ncompleted_at=%s\noutput_root=%s\ngpu=%s\nsource_reused_from=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT_ROOT" "$GPU" "$SOURCE_ROOT" > "$OUT_ROOT/COMPLETED.txt"
printf 'status=complete\ncompleted_at=%s\noutput_root=%s\ngpu=%s\nsource_reused_from=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT_ROOT" "$GPU" "$SOURCE_ROOT" > "$QUEUE_ROOT/COMPLETED.txt"
