#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_ROOT="$SCRIPT_DIR/results"

export CIRS_MODEL_NAME=Qwen3-14B
export CIRS_MODEL_SLUG=qwen3_14b
export CIRS_SOURCE_MODEL=/data01/datasets/Qwen3-14B
export CIRS_ANCHOR_LABEL=TesseraQ
export CIRS_ANCHOR_ROOT="$BASE_ROOT/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829"
export CIRS_CANDIDATE_LABEL=AutoRound
export CIRS_CANDIDATE_ROOT="$BASE_ROOT/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
export CIRS_COMPETITOR_LABEL=DPRQ
export CIRS_COMPETITOR_ROOT="$BASE_ROOT/qwen3_14b_w3_full_budget_pareto_bihcba_20260825"
export CIRS_LAYER_COUNT=40

exec bash "$SCRIPT_DIR/run_cirs_qwen3_8b_w3_20260906.sh" "$1"
