#!/usr/bin/env bash
set -euo pipefail

# Prepare one frozen 32B selector, then keep up to two 4-GPU SPCR trials in
# flight. During each trial's single-GPU CIRS/quality phase, its three source
# shards are released for the next queued trial.
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
ANCHOR_DISPATCH="$RESULT_ROOT/logs/qwen3_32b_autoround_after_current_20261023"
WAVE6_DISPATCH="$RESULT_ROOT/logs/e13_high_beta_queue_wave6_20261023-0500"
LLAMA_DISPATCH="$RESULT_ROOT/logs/llama2_7b_spcr_e13_wave1_20261023-0501"
DISPATCH_ROOT="$RESULT_ROOT/logs/qwen3_32b_spcr_e13_wave1_20261023"
QUEUE_FILE="$PROJECT_ROOT/code/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_e13_grid_wave1_20261023.tsv"
PREPARER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_selector_sharded_20261023.sh"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SELECTOR_SOURCE_SHARDS=2
SELECTOR_SOURCE_MEMORY_GIB=36
SELECTOR_ANCHOR_SHARDS=2
TRIAL_SOURCE_SHARDS=3

mkdir -p "$DISPATCH_ROOT"
[[ -s "$QUEUE_FILE" && -f "$PREPARER" && -f "$RUNNER" ]] || {
  echo "missing Qwen3-32B SPCR queue or runner" >&2
  exit 2
}
PID_FILE="$DISPATCH_ROOT/watcher.pid"
if [[ -s "$PID_FILE" ]]; then
  old_pid=$(<"$PID_FILE")
  if kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$PID_FILE"

while [[ ! -s "$ANCHOR_DISPATCH/COMPLETED.txt" ]]; do
  if [[ -s "$ANCHOR_DISPATCH/FAILED.txt" ]]; then
    printf 'status=blocked\nreason=AutoRound anchor failed\n' > "$DISPATCH_ROOT/BLOCKED.txt"
    exit 1
  fi
  sleep 30
done
ANCHOR_STAMP=$(awk -F= '$1 == "stamp" {print $2; exit}' "$ANCHOR_DISPATCH/started.txt")
[[ "$ANCHOR_STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]] || {
  echo "missing valid AutoRound stamp" >&2
  exit 1
}
while [[ ! -s "$WAVE6_DISPATCH/DISPATCHED.txt" || ! -s "$LLAMA_DISPATCH/DISPATCHED.txt" ]]; do
  sleep 30
done

find_free_group() {
  local count=$1 gpu_state apps gpu used uuid selected=()
  mapfile -t gpu_state < <(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  for gpu in 0 1 2 3 4 5 6 7; do
    read -r uuid used <<< "${gpu_state[$gpu]:-}"
    [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
    if ! grep -Fq "$uuid" <<< "$apps" && (( used <= 2048 )); then
      selected+=("$gpu")
      (( ${#selected[@]} == count )) && break
    fi
  done
  (( ${#selected[@]} == count )) || return 1
  local joined
  joined=$(IFS=,; echo "${selected[*]}")
  printf '%s\n' "$joined"
}

validate_frozen_selector() {
  local stamp=$1
  local selector_root="$CODE_ROOT/research_propagation/results/qwen3_32b_spcr_selector_${stamp}"
  local selector="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_rc2a_ace_selector_${stamp}.json"
  local manifest="$selector_root/freeze_manifest.json"
  local probe="$selector_root/train_probe/probe.json"
  local role_manifest="$CODE_ROOT/research_propagation/configs/data_roles/qwen3_32b_spcr_roles_split42_seed42_source4x2048_${stamp}.json"
  [[ -s "$manifest" && -s "$probe" && -s "$selector" && -s "$role_manifest" ]] || return 1
  "$PYTHON" - "$manifest" "$probe" "$selector" "$role_manifest" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_path, probe_path, selector_path, roles_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
queue = selector.get("ordered_acquisition_queue")
assert manifest.get("method") == "Qwen3-32B-RC2A-ACE-fused-SPCR-train-selector-v1"
assert selector.get("depth") == probe.get("configuration", {}).get("selected_count") == 64
assert selector.get("fold_count") == 4
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert all(isinstance(block, int) and 0 <= block < 64 for block in queue)
assert manifest.get("ordered_acquisition_queue") == queue
assert manifest.get("selector_sha256") == hashlib.sha256(selector_path.read_bytes()).hexdigest()
assert manifest.get("probe_sha256") == hashlib.sha256(probe_path.read_bytes()).hexdigest()
assert manifest.get("data_role_manifest_sha256") == hashlib.sha256(roles_path.read_bytes()).hexdigest()
assert roles.get("seed") == roles.get("split_seed") == 42
PY
  if [[ ! -s "$selector_root/COMPLETED.txt" ]]; then
    printf 'status=completed\nreused_verified_selector=true\nselector=%s\nprobe=%s\nfreeze_manifest=%s\n' \
      "$selector" "$probe" "$manifest" > "$selector_root/COMPLETED.txt"
  fi
}

SELECTOR_STAMP=${QWEN3_32B_SELECTOR_STAMP:-}
if [[ -n "$SELECTOR_STAMP" ]]; then
  [[ "$SELECTOR_STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]] || { echo "invalid selector stamp" >&2; exit 2; }
  validate_frozen_selector "$SELECTOR_STAMP" || { echo "frozen selector validation failed: $SELECTOR_STAMP" >&2; exit 1; }
  printf 'stage=trials\nselector_stamp=%s\nreused_verified_selector=true\n' "$SELECTOR_STAMP" > "$DISPATCH_ROOT/selector.completed"
else
  SELECTOR_GPUS=
  while [[ -z "$SELECTOR_GPUS" ]]; do
    if selected=$(find_free_group $((SELECTOR_SOURCE_SHARDS + SELECTOR_ANCHOR_SHARDS))); then
      SELECTOR_GPUS=$selected
    else
      sleep 30
    fi
  done
  SELECTOR_STAMP=$(date +%Y%m%d-%H%M%S)
  printf 'stage=preparing_selector\ngpu_list=%s\nselector_stamp=%s\nanchor_stamp=%s\n' \
    "$SELECTOR_GPUS" "$SELECTOR_STAMP" "$ANCHOR_STAMP" > "$DISPATCH_ROOT/selector.started"
  if ! bash "$PREPARER" "$SELECTOR_GPUS" "$SELECTOR_STAMP" "$ANCHOR_STAMP" "$SELECTOR_SOURCE_SHARDS" "$SELECTOR_SOURCE_MEMORY_GIB" "$SELECTOR_ANCHOR_SHARDS" \
    > "$DISPATCH_ROOT/selector_${SELECTOR_STAMP}.log" 2>&1; then
    printf 'status=failed\nstage=selector\nselector_stamp=%s\n' "$SELECTOR_STAMP" > "$DISPATCH_ROOT/FAILED.txt"
    exit 1
  fi
  SELECTOR_DONE="$CODE_ROOT/research_propagation/results/qwen3_32b_spcr_selector_${SELECTOR_STAMP}/COMPLETED.txt"
  [[ -s "$SELECTOR_DONE" ]] || { echo "selector preparation missing completion receipt" >&2; exit 1; }
  printf 'stage=trials\nselector_stamp=%s\n' "$SELECTOR_STAMP" > "$DISPATCH_ROOT/selector.completed"
fi

runner_is_alive() {
  local pid=$1 state
  [[ -r "/proc/$pid/stat" ]] || return 1
  state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)
  [[ -n "$state" && "$state" != Z ]]
}

while :; do
  declare -A claimed=()
  active=0
  for marker in "$DISPATCH_ROOT"/*.launched; do
    [[ -f "$marker" ]] || continue
    marker_pid=$(awk -F= '$1 == "runner_pid" {print $2; exit}' "$marker")
    stage_file=$(awk -F= '$1 == "stage_file" {sub(/^[^=]*=/, ""); print; exit}' "$marker")
    if [[ "$marker_pid" =~ ^[0-9]+$ ]] && runner_is_alive "$marker_pid"; then
      ((active+=1))
      gpu_list=$(awk -F= '$1 == "active_gpu_list" {print $2; exit}' "$stage_file" 2>/dev/null || true)
      [[ -n "$gpu_list" ]] || gpu_list=$(awk -F= '$1 == "gpu_list" {print $2; exit}' "$marker")
      IFS=, read -r -a active_gpus <<< "$gpu_list"
      for gpu in "${active_gpus[@]}"; do claimed[$gpu]=1; done
    fi
  done

  pending=0
  launched_this_scan=0
  while IFS=$'\t' read -r beta gamma suffix; do
    [[ -n "$suffix" ]] || continue
    marker="$DISPATCH_ROOT/$suffix.launched"
    [[ -e "$marker" ]] && continue
    pending=1
    state_line=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1); gsub(/[[:space:]]/,"",$2); print $1, $2}')
    mapfile -t gpu_state <<< "$state_line"
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
    selected=()
    for gpu in 0 1 2 3 4 5 6 7; do
      [[ -z "${claimed[$gpu]:-}" ]] || continue
      read -r uuid used <<< "${gpu_state[$gpu]:-}"
      [[ -n "$uuid" && "$used" =~ ^[0-9]+$ ]] || continue
      if grep -Fq "$uuid" <<< "$apps" || (( used > 2048 )); then continue; fi
      selected+=("$gpu")
      (( ${#selected[@]} == TRIAL_SOURCE_SHARDS + 1 )) && break
    done
    (( ${#selected[@]} == TRIAL_SOURCE_SHARDS + 1 )) || continue
    gpu_list=$(IFS=,; echo "${selected[*]}")
    anchor_gpu=${selected[0]}
    stamp=$(date +%Y%m%d-%H%M%S)
    label="qwen3_32b_spcr_e13_${suffix}_${stamp}"
    run_dir="$RESULT_ROOT/$label"
    if [[ -e "$run_dir" ]]; then
      printf 'status=refused_existing_output\nrun_dir=%s\n' "$run_dir" > "$marker"
      continue
    fi
    stage_file="$DISPATCH_ROOT/stages/${label}.stage"
    mkdir -p "$(dirname "$stage_file")"
    printf 'stage=construct\nactive_gpu_list=%s\n' "$gpu_list" > "$stage_file"
    nohup bash "$RUNNER" "$gpu_list" "$beta" "$gamma" "$label" "$ANCHOR_STAMP" "$SELECTOR_STAMP" "$stage_file" \
      >> "$RESULT_ROOT/logs/${label}.launcher.log" 2>&1 < /dev/null &
    runner_pid=$!
    {
      printf 'gpu_list=%s\n' "$gpu_list"
      printf 'runner_pid=%s\n' "$runner_pid"
      printf 'stage_file=%s\n' "$stage_file"
      printf 'beta=%s\ngamma=%s\nlabel=%s\n' "$beta" "$gamma" "$label"
      printf 'launched_at=%s\n' "$(date --iso-8601=seconds)"
    } > "$marker"
    claimed[$anchor_gpu]=1
    for gpu in "${selected[@]:1}"; do claimed[$gpu]=1; done
    launched_this_scan=1
  done < "$QUEUE_FILE"

  if (( pending == 0 && active == 0 )); then
    failed=0
    for marker in "$DISPATCH_ROOT"/*.launched; do
      [[ -f "$marker" ]] || continue
      label=$(awk -F= '$1 == "label" {print $2; exit}' "$marker")
      [[ -s "$RESULT_ROOT/$label/FAILED.txt" ]] && ((failed+=1))
    done
    printf 'status=%s\nfailed_runs=%s\ncompleted_at=%s\n' \
      "$([[ $failed -eq 0 ]] && echo completed || echo completed_with_failures)" \
      "$failed" "$(date --iso-8601=seconds)" > "$DISPATCH_ROOT/ALL_COMPLETED.txt"
    exit 0
  fi
  if (( launched_this_scan == 0 )); then sleep 30; fi
done
