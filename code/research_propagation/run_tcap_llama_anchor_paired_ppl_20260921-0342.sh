#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_llama_anchor_paired_ppl_20260921-0342"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
[[ ! -s "$LOG_FILE" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
[[ -s "$C4_ARROW" ]]
GPU0_USED_MIB="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' '$1 == 0 {gsub(/ MiB/, "", $2); print $2}')"
[[ -n "$GPU0_USED_MIB" && "$GPU0_USED_MIB" -le 4096 ]]

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=matched-segment PPL refresh for existing Llama AutoRound anchor"
echo "physical_gpu=0; concurrent_gpu_experiments=1; training=none; gpu0_prelaunch_used_mib=$GPU0_USED_MIB"
python -u -m research_propagation.evaluate_ppl \
  --model "$ANCHOR" --output "$RUN_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
python -u -m research_propagation.evaluate_ppl \
  --model "$ANCHOR" --output "$RUN_DIR/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --dtype bfloat16
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
