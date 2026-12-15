#!/usr/bin/env bash
set -euo pipefail

# Table D reserves six GPUs. Reuse the two Table H GPUs once their processes
# exit, so deployment measurements overlap the directional diagnostics.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/table3_deployment_after_tableD_20261024"
TABLEH_ROOT="$RESULT_ROOT/logs/qwen3_8b_e13_tableH_after_gpu28_batches_20261024"
TABLED_ROOT="$RESULT_ROOT/logs/tableD_direction_consistency_after_tableH_20261024"
QWEN_DISPATCH_ROOT="$RESULT_ROOT/logs/qwen3_32b_spcr_e13_remaining_wave4_20261023"
QWEN_QUEUE="$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_e13_remaining_after_canary_20261023.tsv"
QWEN_ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/model"
QWEN_ANCHOR_BITS="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_20261023-063801/effective_bitwidth.json"
LLAMA_ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
LLAMA_SPCR="$PROJECT_ROOT/code/research_propagation/results/spcr_E15_fused_band_llama31_8b_local_20261016-1254/spcr_E15_llama31_8b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_table3_deployment_pair_20261024.sh"
SELECTOR="$PROJECT_ROOT/code/research_propagation/select_qwen3_32b_table3_deployment_candidate_20261024.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

mkdir -p "$QUEUE_ROOT"
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"
[[ -s "$RUNNER" && -s "$SELECTOR" && -s "$QWEN_QUEUE" ]] || { echo "missing Table 3 deployment inputs" >&2; exit 2; }
[[ -s "$QWEN_ANCHOR/config.json" && -s "$QWEN_ANCHOR_BITS" ]] || { echo "missing Qwen3-32B anchor or bitwidth audit" >&2; exit 2; }
[[ -s "$LLAMA_ANCHOR/config.json" && -s "$LLAMA_SPCR/config.json" ]] || { echo "missing Llama3.1-8B main-pair checkpoint" >&2; exit 2; }

while [[ ! -s "$TABLED_ROOT/DISPATCHED.txt" ]]; do sleep 60; done
while [[ ! -s "$QWEN_DISPATCH_ROOT/ALL_COMPLETED.txt" ]]; do sleep 60; done
mapfile -t TABLEH_GPUS < <(awk -F= '/^tableH_gpus=/ {gsub(/,/,"\n",$2); print $2}' "$TABLED_ROOT/watcher_state.txt" | sort -n)
((${#TABLEH_GPUS[@]} == 2)) || { echo "Table H GPU pair unavailable in watcher state" >&2; exit 1; }

gpu_is_free() {
  local gpu uuid used apps
  gpu=$1
  IFS=, read -r uuid used < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1);gsub(/[[:space:]]/,"",$2);print $1 "," $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  [[ "$used" =~ ^[0-9]+$ ]] && (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"
}
while ! gpu_is_free "${TABLEH_GPUS[0]}" || ! gpu_is_free "${TABLEH_GPUS[1]}"; do sleep 60; done

STAMP=$(date +%Y%m%d-%H%M%S)
QWEN_OUT="$RESULT_ROOT/table3_qwen3_32b_cirs_selected_${STAMP}"
"$PYTHON" "$SELECTOR" \
  --results-root "$RESULT_ROOT" --dispatch-root "$QWEN_DISPATCH_ROOT" \
  --queue-file "$QWEN_QUEUE" --canary-label qwen3_32b_spcr_e13_b035g055_canary2p2_20261023-211500 \
  --anchor "$QWEN_ANCHOR" --anchor-effective-bits "$QWEN_ANCHOR_BITS" \
  --output-dir "$QWEN_OUT" > "$QUEUE_ROOT/qwen32_selection_receipt.json"

LLAMA_SPECS="$QUEUE_ROOT/llama31_8b_model_specs.json"
cat > "$LLAMA_SPECS" <<JSON
[
  {"label":"Llama3.1-8B-Instruct AutoRound anchor","model":"Llama3.1-8B-Instruct","method":"AutoRound anchor","path":"$LLAMA_ANCHOR","accepted_blocks":[],"representation":"packed","comparison_group":"table3_llama31_8b","effective_bitwidth":4.8304},
  {"label":"Llama3.1-8B-Instruct SPCR E15","model":"Llama3.1-8B-Instruct","method":"fused SPCR E15","path":"$LLAMA_SPCR","accepted_blocks":[6],"representation":"packed","comparison_group":"table3_llama31_8b","effective_bitwidth":4.8304}
]
JSON

nohup bash "$RUNNER" "${TABLEH_GPUS[0]}" "table3_qwen3_32b_cirs_selected_${STAMP}" \
  "$QWEN_OUT/model_specs.json" "$RESULT_ROOT/table3_qwen3_32b_cirs_selected_${STAMP}" "$QWEN_OUT/selection.json" \
  > "$RESULT_ROOT/logs/table3_qwen3_32b_cirs_selected_${STAMP}.launcher.log" 2>&1 < /dev/null &
QWEN_PID=$!
nohup bash "$RUNNER" "${TABLEH_GPUS[1]}" "table3_llama31_8b_e15_${STAMP}" \
  "$LLAMA_SPECS" "$RESULT_ROOT/table3_llama31_8b_e15_${STAMP}" \
  > "$RESULT_ROOT/logs/table3_llama31_8b_e15_${STAMP}.launcher.log" 2>&1 < /dev/null &
LLAMA_PID=$!
printf 'qwen_gpu=%s\nqwen_pid=%s\nqwen_out=%s\nllama_gpu=%s\nllama_pid=%s\nllama_out=%s\nstarted_at=%s\n' \
  "${TABLEH_GPUS[0]}" "$QWEN_PID" "$RESULT_ROOT/table3_qwen3_32b_cirs_selected_${STAMP}" \
  "${TABLEH_GPUS[1]}" "$LLAMA_PID" "$RESULT_ROOT/table3_llama31_8b_e15_${STAMP}" \
  "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/dispatch.log"
printf 'status=dispatched\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
