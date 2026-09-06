#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
PUBLIC_BASE="$SCRIPT_DIR/../public_baselines/results"

export CIRS_MODEL_NAME=Qwen3-32B
export CIRS_MODEL_SLUG=qwen3_32b
export CIRS_SOURCE_MODEL=/data01/datasets/Qwen3-32B
export CIRS_ANCHOR_LABEL=TesseraQ
export CIRS_ANCHOR_ROOT="$PUBLIC_BASE/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829"
export CIRS_CANDIDATE_LABEL=AutoRound
export CIRS_CANDIDATE_ROOT="$BASE_ROOT/qwen3_32b_w3_autoround_full_128x2048_i200_20260825"
export CIRS_COMPETITOR_LABEL=AutoRound
export CIRS_COMPETITOR_ROOT="$BASE_ROOT/qwen3_32b_w3_autoround_full_128x2048_i200_20260825"
export CIRS_LAYER_COUNT=64
export CIRS_SHORTLIST_SIZE=40

exec bash "$SCRIPT_DIR/run_cirs_qwen3_8b_w3_20260906.sh" "$1"
