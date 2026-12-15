#!/usr/bin/env bash
set -Eeuo pipefail

# Args: four distinct physical GPU IDs, timestamp.
GPU_LIST=${1:?four comma-separated physical GPU IDs required}
STAMP=${2:?timestamp YYYYMMDD-HHMMSS required}
IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
[[ ${#GPU_IDS[@]} -eq 4 ]] || { echo "exactly four GPUs are required" >&2; exit 2; }
[[ "$(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l)" -eq 4 ]] || { echo "GPU IDs must be distinct" >&2; exit 2; }
for id in "${GPU_IDS[@]}"; do [[ "$id" =~ ^[0-7]$ ]] || { echo "invalid GPU ID: $id" >&2; exit 2; }; done
[[ "$STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]] || { echo "invalid timestamp" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
ANCHOR_ROOT="$RESULT_ROOT/qwen3_8_27b_autoround_unified_seed42_20261026-191458"
ANCHOR=$(<"$ANCHOR_ROOT/checkpoint_path.txt")
PREFLIGHT="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_spcr_adapter_preflight_20261024.sh"
PIPELINE="$PROJECT_ROOT/code/research_propagation/run_qwen3_8_27b_spcr_e13_pipeline_20261024.sh"

[[ -s "$ANCHOR/config.json" ]] || { echo "Qwen3.8-27B AutoRound anchor is incomplete: $ANCHOR" >&2; exit 2; }
[[ -s "$PREFLIGHT" && -s "$PIPELINE" ]] || { echo "Qwen3.8-27B SPCR runner is missing" >&2; exit 2; }

PREFLIGHT_GPU=${GPU_IDS[0]}
bash "$PREFLIGHT" "$PREFLIGHT_GPU" "$STAMP" "$ANCHOR"
PREFLIGHT_RESULT="$RESULT_ROOT/qwen3_8_27b_spcr_adapter_preflight_$STAMP/preflight/preflight.json"
STATUS=$(/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python - "$PREFLIGHT_RESULT" <<'PY'
import json, sys
print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", ""))
PY
)
[[ "$STATUS" == passed ]] || { echo "Qwen3.8-27B adapter preflight did not pass: $STATUS" >&2; exit 1; }

bash "$PIPELINE" "$GPU_LIST" "$STAMP" "$ANCHOR"
