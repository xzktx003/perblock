#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RESULT_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_suffix_counterfactual_gate0_qwen3_8b_20260920-1855"
mkdir -p "$RESULT_DIR"
LOG_FILE="$RESULT_DIR/console.log"
exec > >(tee -a "$LOG_FILE") 2>&1

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "physical_gpu=0; concurrent_gpu_experiments=1"
python -u code/research_propagation/probe_tcap_suffix_counterfactual.py \
  --source /data01/datasets/Qwen3-8B \
  --anchor code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model \
  --output "$RESULT_DIR/probe.json" \
  --segments 4 \
  --seqlen 2048 \
  --bits 3 \
  --group-size 128 \
  --k 4
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
