#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
REFERENCE_MODEL="/data01/datasets/Qwen3-4B-Instruct-2507"
TRANSFORMED_MODEL="code/research_propagation/results/tfqc_qwen3_4b_gate0a1_retry2_20260918-142400/quarot_model/transformed_model"
OUTPUT_DIR="code/public_baselines/results/tfqc_qwen3_4b_gate0a2_20260918-144300"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
LOG_FILE="$OUTPUT_DIR/gate0a2.log"

cd "$ROOT"
mkdir -p "$OUTPUT_DIR"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="code"

assert_gpu0_idle() {
  local memory_used
  local compute_pids
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0 | tr -d '[:space:]')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )); then
    printf 'Refusing to use GPU0: memory_used_mib=%s\n' "$memory_used"
    return 1
  fi
  if [[ -n "$compute_pids" ]]; then
    printf 'Refusing to use GPU0: compute_pids=%s\n' "$compute_pids"
    return 1
  fi
}

printf 'Gate-0A2 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Physical GPU: 0; one visible GPU; serial model evaluation\n'
printf 'Protocol: WikiText-2 raw validation, seqlen=2048, first 8 segments, BF16\n'

assert_gpu0_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$REFERENCE_MODEL" \
  --output "$OUTPUT_DIR/reference_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

assert_gpu0_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$TRANSFORMED_MODEL" \
  --output "$OUTPUT_DIR/quarot_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

"$PYTHON" code/research_propagation/evaluate_tfqc_quarot_ppl_gate0a2.py \
  --reference-result "$OUTPUT_DIR/reference_wikitext2_validation.json" \
  --candidate-result "$OUTPUT_DIR/quarot_wikitext2_validation.json" \
  --output "$OUTPUT_DIR/tfqc_quarot_ppl_gate0a2_20260918-144300.json" \
  --physical-gpu 0 \
  --max-ppl-increase-percent 1.0

printf 'Gate-0A2 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
