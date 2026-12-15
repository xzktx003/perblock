#!/usr/bin/env bash
set -euo pipefail

# Run the three missing Llama3.1-8B-Instruct IFEval rows on one reserved
# Table-3 GPU after its deployment pair completes. This keeps the 6-job cap
# and avoids racing Table-D or Llama2 deployment dispatchers.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/llama31_8b_ifeval_after_table3_20261024"
TABLE3_ROOT="$RESULT_ROOT/logs/table3_deployment_after_tableD_20261024"
TABLED_ROOT="$RESULT_ROOT/logs/tableD_direction_consistency_after_tableH_20261024"
IFEVAL_SCRIPT="$PROJECT_ROOT/code/research_propagation/evaluate_ifeval_lm_eval_cached_20261023.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

BASE_MODEL=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-8B-Instruct
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
SPCR="$PROJECT_ROOT/code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"

mkdir -p "$QUEUE_ROOT"
[[ -s "$IFEVAL_SCRIPT" ]] || { echo "missing IFEval evaluator: $IFEVAL_SCRIPT" >&2; exit 2; }
if [[ -s "$QUEUE_ROOT/COMPLETED.txt" ]]; then exit 0; fi
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$old_state" && "$old_state" != Z ]]; then
      echo "IFEval dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

# The deployment dispatcher writes an absolute llama_out path only after both
# Table-3 pairs have been allocated.
while [[ ! -s "$TABLE3_ROOT/dispatch.log" ]] || ! grep -q '^llama_out=' "$TABLE3_ROOT/dispatch.log"; do sleep 60; done
LLAMA3_OUT=$(awk -F= '$1 == "llama_out" {print substr($0, index($0,"=")+1); exit}' "$TABLE3_ROOT/dispatch.log")
[[ -n "$LLAMA3_OUT" ]] || { echo "Table-3 Llama output path missing" >&2; exit 2; }
while [[ ! -s "$LLAMA3_OUT/COMPLETED.txt" ]]; do sleep 60; done

# Require a complete source model transfer and both matched checkpoints.
while [[ ! -s "$BASE_MODEL/config.json" || ! -s "$BASE_MODEL/tokenizer_config.json" || \
        ! -s "$BASE_MODEL/model.safetensors.index.json" || \
        ! -s "$BASE_MODEL/model-00001-of-00004.safetensors" || \
        ! -s "$BASE_MODEL/model-00002-of-00004.safetensors" || \
        ! -s "$BASE_MODEL/model-00003-of-00004.safetensors" || \
        ! -s "$BASE_MODEL/model-00004-of-00004.safetensors" || \
        ! -s "$ANCHOR/config.json" || ! -s "$ANCHOR/tokenizer_config.json" || \
        ! -s "$SPCR/config.json" || ! -s "$SPCR/tokenizer_config.json" ]]; do sleep 60; done

# Use only one of the GPUs reserved for the Table-3 deployment pair. Table D
# excludes this pair, and the later Llama2 Table-3 dispatcher also excludes it.
mapfile -t RESERVED_GPUS < <(awk -F= '/^tableH_gpus=/ {gsub(/,/,"\n",$2); print $2}' "$TABLED_ROOT/watcher_state.txt" | sort -n)
((${#RESERVED_GPUS[@]} == 2)) || { echo "Table-3 reserved GPU pair unavailable" >&2; exit 2; }

free_reserved_gpu() {
  local gpu uuid used apps
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in "${RESERVED_GPUS[@]}"; do
    IFS=, read -r uuid used < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1);gsub(/[[:space:]]/,"",$2);print $1 "," $2}')
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"; then
      printf '%s\n' "$gpu"
      return 0
    fi
  done
  return 1
}

active_experiment_roots() {
  ps -eo stat=,args= | awk \
    '$1 !~ /^Z/ && $2 == "bash" && (
      $3 ~ /run_qwen3_32b_spcr_e13_trial_sharded_20261023\.sh$/ ||
      $3 ~ /run_llama2_7b_spcr_e13_trial_20261023\.sh$/ ||
      $3 ~ /run_feishu_qwen3_8b_e13_tableH_single_step_20261024\.sh$/ ||
      $3 ~ /run_tableD_direction_consistency_20261024\.sh$/ ||
      $3 ~ /run_table3_deployment_pair_20261024\.sh$/
    ) { n++ }
    $1 !~ /^Z/ && index($0, "evaluate_ifeval_lm_eval_cached_20261023.py") > 0 { n++ }
    END { print n + 0 }'
}

while :; do
  ACTIVE=$(active_experiment_roots)
  GPU=$(free_reserved_gpu || true)
  if (( ACTIVE < 6 )) && [[ -n "$GPU" ]]; then break; fi
  sleep 30
done

STAMP=$(date +%Y%m%d-%H%M%S)
OUT_ROOT="$RESULT_ROOT/llama31_8b_ifeval_$STAMP"
mkdir -p "$OUT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"
printf 'gpu=%s\nreserved_gpus=%s,%s\nlabel=%s\nstarted_at=%s\n' \
  "$GPU" "${RESERVED_GPUS[0]}" "${RESERVED_GPUS[1]}" "$STAMP" "$(date --iso-8601=seconds)" > "$OUT_ROOT/config.txt"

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

printf 'status=complete\ncompleted_at=%s\noutput_root=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT_ROOT" > "$QUEUE_ROOT/COMPLETED.txt"
