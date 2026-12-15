#!/usr/bin/env bash
set -euo pipefail

export TFQC_CONTEXT_RISK_RUN_ID="gate0d5_20260918-222309"
export TFQC_CONTEXT_RISK_RUN_LABEL="Gate-0D5"

selected_gpu=""
while IFS= read -r physical_gpu; do
  physical_gpu="${physical_gpu//[[:space:]]/}"
  [[ "$physical_gpu" =~ ^[0-9]+$ ]] || continue
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$physical_gpu" | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$physical_gpu" | tr -d '[:space:]')"
  if [[ "$memory_used" =~ ^[0-9]+$ ]] && (( memory_used <= 1024 )) && [[ -z "$compute_pids" ]]; then
    selected_gpu="$physical_gpu"
    break
  fi
done < <(nvidia-smi --query-gpu=index --format=csv,noheader)

if [[ -z "$selected_gpu" ]]; then
  printf 'No idle physical GPU found; no model or experiment process was started.\n' >&2
  exit 1
fi

export TFQC_CONTEXT_RISK_PHYSICAL_GPU="$selected_gpu"
exec "$(dirname "$0")/run_tfqc_context_risk_profile_gate0d1_20260918-211255.sh" "$@"
