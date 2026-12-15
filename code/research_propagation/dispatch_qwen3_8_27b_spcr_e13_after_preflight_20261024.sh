#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$PROJECT_ROOT/code"
RESEARCH_ROOT="$CODE_ROOT/research_propagation"
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
ANCHOR_QUEUE="${QWEN27_ANCHOR_QUEUE:-$RESULT_ROOT/logs/qwen3_8_27b_autoround_after_bf16_20261024}"
PREFLIGHT_QUEUE="${QWEN27_PREFLIGHT_QUEUE:-$RESULT_ROOT/logs/qwen3_8_27b_spcr_adapter_preflight_after_autoround_20261024}"
QUEUE_ROOT="${QWEN27_SPCR_QUEUE:-$RESULT_ROOT/logs/qwen3_8_27b_spcr_e13_after_preflight_20261024}"
RUNNER="$RESEARCH_ROOT/run_qwen3_8_27b_spcr_e13_pipeline_20261024.sh"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" || -s "$QUEUE_ROOT/SKIPPED.txt" ]]; then
  echo "Qwen3.8-27B SPCR-E13 queue already resolved"
  exit 0
fi
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$old_state" && "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
[[ -s "$RUNNER" ]] || { echo "missing Qwen3.8-27B SPCR-E13 pipeline" >&2; exit 2; }
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'watcher_pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

while [[ ! -s "$ANCHOR_QUEUE/DISPATCHED.txt" ]]; do sleep 60; done
ANCHOR_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$ANCHOR_QUEUE/DISPATCHED.txt")
[[ -n "$ANCHOR_OUTPUT" ]] || { echo "AutoRound receipt has no output path" >&2; exit 2; }
while [[ ! -s "$ANCHOR_OUTPUT/COMPLETED.txt" && ! -s "$ANCHOR_OUTPUT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$ANCHOR_OUTPUT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=Qwen3.8-27B AutoRound anchor failed\nanchor_output=%s\n' \
    "$ANCHOR_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi
ANCHOR=$(tr -d '\r\n' < "$ANCHOR_OUTPUT/checkpoint_path.txt" 2>/dev/null || true)
if [[ -z "$ANCHOR" || ! -s "$ANCHOR/config.json" ]]; then
  printf 'status=skipped\nreason=clean AutoRound text anchor is unavailable\nanchor_output=%s\n' \
    "$ANCHOR_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi

while [[ ! -s "$PREFLIGHT_QUEUE/DISPATCHED.txt" && ! -s "$PREFLIGHT_QUEUE/SKIPPED.txt" ]]; do sleep 60; done
if [[ -s "$PREFLIGHT_QUEUE/SKIPPED.txt" ]]; then
  printf 'status=skipped\nreason=adapter preflight was skipped\npreflight_receipt=%s\n' \
    "$PREFLIGHT_QUEUE/SKIPPED.txt" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi
PREFLIGHT_OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' "$PREFLIGHT_QUEUE/DISPATCHED.txt")
[[ -n "$PREFLIGHT_OUTPUT" ]] || { echo "preflight receipt has no output path" >&2; exit 2; }
while [[ ! -s "$PREFLIGHT_OUTPUT/COMPLETED.txt" && ! -s "$PREFLIGHT_OUTPUT/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$PREFLIGHT_OUTPUT/FAILED.txt" ]]; then
  printf 'status=skipped\nreason=Qwen3.8-27B adapter preflight failed\npreflight_output=%s\n' \
    "$PREFLIGHT_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi
PREFLIGHT_STATUS=$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("status",""))' \
  "$PREFLIGHT_OUTPUT/preflight/preflight.json")
if [[ "$PREFLIGHT_STATUS" != passed ]]; then
  printf 'status=skipped\nreason=adapter preflight status is not passed\npreflight_status=%s\npreflight_output=%s\n' \
    "$PREFLIGHT_STATUS" "$PREFLIGHT_OUTPUT" > "$QUEUE_ROOT/SKIPPED.txt"
  exit 0
fi

active_experiment_roots() {
  ps -eo stat=,args= | awk '$1 !~ /^Z/ && (($2 == "bash" && $3 ~ /code\/research_propagation\/run_.*\.sh$/) || $0 ~ /resume_qwen3_32b_spcr_quality_20261026\.py/) {n++} END {print n+0}'
}

active_gpu_programs() {
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
    | awk 'NF {gsub(/[[:space:]]/, ""); seen[$0]=1} END {print length(seen)}'
}

eligible_gpu_list() {
  local gpu index uuid used apps
  mapfile -t state < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | awk -F, '{for(i=1;i<=3;i++)gsub(/[[:space:]]/,"",$i);print $1, $2, $3}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r index uuid used <<< "${state[$gpu]:-}"
    [[ "$index" == "$gpu" && -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    # Keep the four-card 27B run isolated from other active evaluations; the
    # previous memory-only admission could colocate two large models.
    (( used <= 4096 )) && ! grep -Fq "$uuid" <<< "$apps" && printf '%s\n' "$gpu"
  done | head -4
}

while :; do
  roots=$(active_experiment_roots)
  gpu_programs=$(active_gpu_programs)
  mapfile -t eligible_gpus < <(eligible_gpu_list)
  if [[ "$roots" =~ ^[0-9]+$ && "$gpu_programs" =~ ^[0-9]+$ ]] \
    && (( roots < 8 && gpu_programs + 4 <= 8 && ${#eligible_gpus[@]} >= 4 )); then break; fi
  sleep 60
done

GPU_LIST=$(IFS=,; echo "${eligible_gpus[*]:0:4}")
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_$STAMP"
OUTPUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU_LIST" "$STAMP" "$ANCHOR" \
  > "$QUEUE_ROOT/$LABEL.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'status=dispatched\ngpu_list=%s\nlabel=%s\nrunner_pid=%s\noutput=%s\nanchor=%s\nanchor_output=%s\npreflight_output=%s\npreflight_status=%s\nstarted_at=%s\n' \
  "$GPU_LIST" "$LABEL" "$RUN_PID" "$OUTPUT" "$ANCHOR" "$ANCHOR_OUTPUT" "$PREFLIGHT_OUTPUT" "$PREFLIGHT_STATUS" \
  "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
