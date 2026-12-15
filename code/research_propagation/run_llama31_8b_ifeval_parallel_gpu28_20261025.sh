#!/usr/bin/env bash
set -Eeuo pipefail

GPU=${1:?physical GPU index required}
STAMP=${2:?timestamp required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be 0..7" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/llama31_8b_ifeval_after_table3_20261024"
OUT_ROOT="$RESULT_ROOT/llama31_8b_ifeval_parallel_${STAMP}"
IFEVAL_SCRIPT="$PROJECT_ROOT/code/research_propagation/evaluate_ifeval_lm_eval_cached_20261023.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

BASE_MODEL=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-8B-Instruct
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
SPCR="$PROJECT_ROOT/code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"

mkdir -p "$OUT_ROOT" "$QUEUE_ROOT"
[[ ! -e "$OUT_ROOT/COMPLETED.txt" ]] || { echo "refusing existing output: $OUT_ROOT" >&2; exit 2; }
[[ ! -s "$QUEUE_ROOT/COMPLETED.txt" ]] || { echo "Llama31 IFEval queue already complete" >&2; exit 2; }
for path in "$IFEVAL_SCRIPT" "$BASE_MODEL/config.json" "$BASE_MODEL/tokenizer_config.json" \
            "$ANCHOR/config.json" "$ANCHOR/tokenizer_config.json" \
            "$SPCR/config.json" "$SPCR/tokenizer_config.json"; do
  [[ -s "$path" ]] || { echo "missing IFEval input: $path" >&2; exit 2; }
done

on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\noutput_root=%s\n' \
    "$status" "$(date --iso-8601=seconds)" "$OUT_ROOT" > "$OUT_ROOT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

printf 'gpu=%s\nstamp=%s\nbase=%s\nanchor=%s\nspcr=%s\nstarted_at=%s\n' \
  "$GPU" "$STAMP" "$BASE_MODEL" "$ANCHOR" "$SPCR" "$(date --iso-8601=seconds)" > "$OUT_ROOT/config.txt"
printf 'status=running\noutput_root=%s\ngpu=%s\nstamp=%s\n' \
  "$OUT_ROOT" "$GPU" "$STAMP" > "$QUEUE_ROOT/MANUAL_DISPATCHED.txt"

run_ifeval() {
  local model_key=$1 condition=$2 model=$3
  "$PYTHON" -u "$IFEVAL_SCRIPT" \
    --model "$model" --model-key "$model_key" --condition "$condition" \
    --output "$OUT_ROOT/$model_key.json" --batch-size 1 --dtype bfloat16 \
    --device cuda:0 --trust-remote-code \
    > "$OUT_ROOT/$model_key.stdout.log" 2> "$OUT_ROOT/$model_key.stderr.log"
}

run_ifeval llama31_8b_float_source "Llama3.1-8B-Instruct 浮点源" "$BASE_MODEL"
run_ifeval llama31_8b_autoround_anchor "Llama3.1-8B-Instruct AutoRound 锚点" "$ANCHOR"
run_ifeval llama31_8b_spcr_e15 "Llama3.1-8B-Instruct SPCR E15" "$SPCR"

printf 'status=complete\ncompleted_at=%s\noutput_root=%s\ngpu=%s\nstamp=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT_ROOT" "$GPU" "$STAMP" > "$OUT_ROOT/COMPLETED.txt"
printf 'status=complete\ncompleted_at=%s\noutput_root=%s\ngpu=%s\nstamp=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT_ROOT" "$GPU" "$STAMP" > "$QUEUE_ROOT/COMPLETED.txt"
