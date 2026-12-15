#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
SCRIPT="code/research_propagation/evaluate_tfqc_quarot_tied_head_gate0b1_20260918_155500.py"
TRANSFORMED_MODEL="code/research_propagation/results/tfqc_qwen3_4b_gate0a1_retry2_20260918-142400/quarot_model/transformed_model"
RESULT_ROOT="code/public_baselines/results/tfqc_qwen3_4b_tied_head_gate0b1_retry1_20260918-160702"
LOG_FILE="$RESULT_ROOT/gate0b1.log"

cd "$ROOT"
if [[ -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing Gate-0B1 result directory.\n' >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="code"
export TOKENIZERS_PARALLELISM=false

assert_selected_gpu_idle() {
  local memory_used
  local compute_pids
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | tr -d '[:space:]')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )); then
    printf 'Refusing to use physical GPU1: memory_used_mib=%s\n' "$memory_used"
    return 1
  fi
  if [[ -n "$compute_pids" ]]; then
    printf 'Refusing to use physical GPU1: compute_pids=%s\n' "$compute_pids"
    return 1
  fi
}

assert_selected_gpu_idle
printf 'Gate-0B1 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Protocol: in-memory BF16 alias of QuaRot lm_head.weight to input embedding weight\n'
printf 'Controls: original and untied QuaRot Gate-0A2 results on WikiText-2 validation\n'
printf 'Candidate: first 8 windows, seqlen=2048, 16,376 scored tokens, physical GPU1 only\n'
printf 'No W3 quantization, training, or checkpoint export in this screen\n'
nvidia-smi --query-gpu=index,name,memory.used --format=csv -i 1

"$PYTHON" "$SCRIPT" run \
  --model "$TRANSFORMED_MODEL" \
  --output "$RESULT_ROOT/tied_quarot_wikitext2_validation.json" \
  --physical-gpu 1

"$PYTHON" "$SCRIPT" compare \
  --reference-result code/public_baselines/results/tfqc_qwen3_4b_gate0a2_20260918-144300/reference_wikitext2_validation.json \
  --untied-result code/public_baselines/results/tfqc_qwen3_4b_gate0a2_20260918-144300/quarot_wikitext2_validation.json \
  --tied-result "$RESULT_ROOT/tied_quarot_wikitext2_validation.json" \
  --output "$RESULT_ROOT/tfqc_quarot_tied_head_gate0b1_retry1_20260918-160702.json" \
  --max-ppl-increase-percent 1.0

printf 'Gate-0B1 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
