#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
SCRIPT="code/research_propagation/evaluate_tfqc_tied_global_perm_gate0b2_20260918_161000.py"
MODEL="/data01/datasets/Qwen3-4B-Instruct-2507"
OUTPUT_DIR="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_gate0b2_20260918-161000"
LOG_FILE="$OUTPUT_DIR/gate0b2.log"

cd "$ROOT"
if [[ -e "$OUTPUT_DIR" ]]; then
  printf 'Refusing to overwrite an existing Gate-0B2 result directory.\n' >&2
  exit 1
fi
mkdir -p "$OUTPUT_DIR"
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
printf 'Gate-0B2 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Model: original Qwen3-4B-Instruct-2507; baseline then permuted candidate in one process\n'
printf 'Transformation: one deterministic global hidden permutation sorted by cross-layer input-column range score\n'
printf 'Quantization group size used by ordering score: 128; no seed, training, quantization or checkpoint export\n'
printf 'WikiText-2 validation: first 8 windows, seqlen=2048, 16,376 scored tokens, physical GPU1 only\n'
nvidia-smi --query-gpu=index,name,memory.used --format=csv -i 1

"$PYTHON" "$SCRIPT" \
  --model "$MODEL" \
  --output-dir "$OUTPUT_DIR" \
  --physical-gpu 1 \
  --group-size 128

printf 'Gate-0B2 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
