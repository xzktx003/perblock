#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
BITWIDTH_ROOT="$SCRIPT_DIR/../public_baselines/results/effective_bitwidth_llama31_8b_20260826"

export CIRS_MODEL_NAME=Llama-3.1-8B-Instruct
export CIRS_MODEL_SLUG=llama31_8b
export CIRS_SOURCE_MODEL=/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct
export CIRS_ANCHOR_LABEL=AutoRound
export CIRS_ANCHOR_ROOT="$BASE_ROOT/llama31_8b_w3_autoround_full_128x2048_i200_20260825"
export CIRS_ANCHOR_BITWIDTH="$BITWIDTH_ROOT/autoround.json"
export CIRS_CANDIDATE_LABEL=QDQ
export CIRS_CANDIDATE_ROOT="$BASE_ROOT/llama31_8b_w3_qdq_full_128x2048_i200_20260825"
export CIRS_COMPETITOR_LABEL=DPRQ
export CIRS_COMPETITOR_ROOT="$BASE_ROOT/llama31_8b_w3_full_budget_pareto_bihcba_20260825"
export CIRS_COMPETITOR_BITWIDTH="$BITWIDTH_ROOT/pareto.json"
export CIRS_LAYER_COUNT=32
export CIRS_SHORTLIST_SIZE=32

exec bash "$SCRIPT_DIR/run_cirs_qwen3_8b_w3_20260906.sh" "$1"
