#!/usr/bin/env bash
# Per-GPU process counting (eval child sets CUDA_VISIBLE_DEVICES).
running_evals_on_gpu() {
  local gpu="${1:?gpu id}"
  local pattern="${2:-evaluate_full_tasks.py}"
  local count=0
  local pid cvd
  for pid in $(pgrep -f "$pattern" 2>/dev/null || true); do
    [[ -r "/proc/${pid}/environ" ]] || continue
    cvd=$(tr '\0' '\n' < "/proc/${pid}/environ" | grep -E '^CUDA_VISIBLE_DEVICES=' | cut -d= -f2- || true)
    if [[ -z "$cvd" && "$gpu" == "0" ]]; then
      count=$((count + 1))
    elif [[ "$cvd" == "$gpu" ]]; then
      count=$((count + 1))
    fi
  done
  echo "$count"
}

running_quants_on_gpu() {
  local gpu="${1:?gpu id}"
  running_evals_on_gpu "$gpu" "quantize_(loq|with_objective)\\.py"
}
