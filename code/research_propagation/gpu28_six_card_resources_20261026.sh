#!/usr/bin/env bash

# All eight server-28 GPUs are visible; at most six physical cards may run jobs.
GPU28_ALLOWED_GPU_LIST=0,1,2,3,4,5,6,7
GPU28_ALLOWED_GPU_IDS=(0 1 2 3 4 5 6 7)
GPU28_MAX_ACTIVE_GPU_CARDS=6
GPU28_PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

gpu28_six_card_active_gpu_programs() {
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null \
    | awk 'NF {gsub(/[[:space:]]/, ""); seen[$0]=1} END {print length(seen)}'
}

gpu28_six_card_active_task_roots() {
  "$GPU28_PYTHON" - <<'PY'
import os
import shlex
import subprocess

count = 0
rows = subprocess.check_output(["ps", "-eo", "pid=,stat=,args="], text=True)
for row in rows.splitlines():
    fields = row.strip().split(maxsplit=2)
    if len(fields) != 3 or fields[1].startswith("Z"):
        continue
    try:
        pid = int(fields[0])
        argv = shlex.split(fields[2])
    except (ValueError, OSError):
        continue
    if pid == os.getpid():
        continue
    if (
        len(argv) >= 2
        and argv[0] == "bash"
        and "code/research_propagation/run_" in argv[1]
        and argv[1].endswith(".sh")
    ) or "resume_qwen3_32b_spcr_quality_20261026.py" in fields[2] \
      or "resume_qwen3_8_27b_autoround_six_tasks_gpu28_20261027.py" in fields[2]:
        count += 1
print(count)
PY
}

gpu28_six_card_task_count() {
  local apps roots
  apps=$(gpu28_six_card_active_gpu_programs)
  roots=$(gpu28_six_card_active_task_roots)
  [[ "$apps" =~ ^[0-9]+$ && "$roots" =~ ^[0-9]+$ ]] || return 1
  if (( apps > roots )); then printf '%s\n' "$apps"; else printf '%s\n' "$roots"; fi
}

gpu28_six_card_memory_ready() {
  local minimum_free_mib=${1:-36864}
  local active available=0 gpu
  active=$(gpu28_six_card_active_gpu_programs || echo 99)
  [[ "$active" =~ ^[0-9]+$ ]] || return 1
  for gpu in "${GPU28_ALLOWED_GPU_IDS[@]}"; do
    if gpu28_six_card_gpu_list_memory_ready "$gpu" "$minimum_free_mib"; then
      ((available += 1))
    fi
  done
  (( active < GPU28_MAX_ACTIVE_GPU_CARDS && available >= GPU28_MAX_ACTIVE_GPU_CARDS - active ))
}

gpu28_six_card_gpu_list_memory_ready() {
  local gpu_list=$1 minimum_free_mib=${2:-36864}
  local rows row index uuid free apps
  local -A state_by_gpu=()
  local -A requested_seen=()
  mapfile -t rows < <(
    nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits 2>/dev/null \
      | awk -F, '{for (i=1;i<=3;i++) gsub(/[[:space:]]/, "", $i); print $1, $2, $3}'
  )
  (( ${#rows[@]} == 8 )) || return 1
  for row in "${rows[@]}"; do
    read -r index uuid free <<< "$row"
    [[ "$index" =~ ^[0-7]$ && -n "$uuid" && "$free" =~ ^[0-9]+$ ]] || return 1
    state_by_gpu[$index]="$uuid $free"
  done
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  IFS=, read -r -a requested_gpus <<< "$gpu_list"
  (( ${#requested_gpus[@]} > 0 && ${#requested_gpus[@]} <= GPU28_MAX_ACTIVE_GPU_CARDS )) || return 1
  for index in "${requested_gpus[@]}"; do
    [[ "$index" =~ ^[0-7]$ ]] || return 1
    [[ -z "${requested_seen[$index]:-}" ]] || return 1
    requested_seen[$index]=1
    read -r uuid free <<< "${state_by_gpu[$index]:-}"
    [[ -n "$uuid" && "$free" =~ ^[0-9]+$ ]] || return 1
    (( free >= minimum_free_mib )) || return 1
    grep -Fq "$uuid" <<< "$apps" && return 1
  done
  return 0
}

gpu28_six_card_wait_for_gpus() {
  local gpu_list=$1 minimum_free_mib=${2:-36864}
  local count requested_count
  IFS=, read -r -a requested_gpus <<< "$gpu_list"
  requested_count=${#requested_gpus[@]}
  (( requested_count > 0 && requested_count <= GPU28_MAX_ACTIVE_GPU_CARDS )) || return 2
  while :; do
    count=$(gpu28_six_card_active_gpu_programs || echo 99)
    if [[ "$count" =~ ^[0-9]+$ ]] && (( count + requested_count <= GPU28_MAX_ACTIVE_GPU_CARDS )) \
      && gpu28_six_card_gpu_list_memory_ready "$gpu_list" "$minimum_free_mib"; then
      return 0
    fi
    sleep 60
  done
}

gpu28_six_card_wait_for_slot() {
  local minimum_free_mib=${1:-36864}
  local count gpu
  while :; do
    count=$(gpu28_six_card_active_gpu_programs || echo 99)
    if [[ "$count" =~ ^[0-9]+$ ]] && (( count < GPU28_MAX_ACTIVE_GPU_CARDS )); then
      for gpu in "${GPU28_ALLOWED_GPU_IDS[@]}"; do
        if gpu28_six_card_gpu_list_memory_ready "$gpu" "$minimum_free_mib"; then
          return 0
        fi
      done
    fi
    sleep 60
  done
}
