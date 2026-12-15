#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
LABEL=qwen3_32b_spcr_e13_b035g060_20261024-032418
OUT="$RESULT_ROOT/$LABEL"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_qwen3_32b_spcr_e13_trial_sharded_20261023.sh"
QUEUE_ROOT="$RESULT_ROOT/logs/qwen3_32b_spcr_quality_resume_gpu28_20261025"
ANCHOR_STAMP=20261023-063801
SELECTOR_STAMP=20261023-203930
MAX_ACTIVE_ROOTS=6
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

mkdir -p "$QUEUE_ROOT"
exec >> "$QUEUE_ROOT/dispatcher.log" 2>&1
exec 9>"$QUEUE_ROOT/dispatcher.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"

quality_ready() {
  [[ -s "$OUT/quality/result_summary.json" && -s "$OUT/quality/quality/final/six_tasks_full.json" ]] || return 1
  local status six_complete
  status=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$OUT/quality/result_summary.json") || return 1
  six_complete=$("$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(int(d.get("complete") is True and d.get("completed_tasks", 0) == 6))' "$OUT/quality/quality/final/six_tasks_full.json") || return 1
  [[ "$status" == complete && "$six_complete" == 1 ]]
}

if [[ -s "$QUEUE_ROOT/COMPLETED.txt" ]]; then
  exit 0
fi
if [[ -s "$OUT/COMPLETED.txt" ]]; then
  if quality_ready; then
    printf 'status=already_complete\nchecked_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/COMPLETED.txt"
    exit 0
  fi
  printf 'status=finished_without_main_table_metrics\nchecked_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/FAILED.txt"
  exit 3
fi
[[ -s "$OUT/screen_result_summary.json" && -s "$OUT/run/exact/$LABEL/result_summary.json" ]] || {
  printf 'status=blocked\nreason=screen_artifacts_missing\nchecked_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/BLOCKED.txt"
  exit 2
}
[[ -s "$RUNNER" ]] || {
  printf 'status=blocked\nreason=runner_missing\nrunner=%s\n' "$RUNNER" > "$QUEUE_ROOT/BLOCKED.txt"
  exit 2
}

active_experiment_roots() {
  ps -eo args= | awk '$1 == "bash" && $2 ~ /(^|\/)run_[^/]+\.sh$/ { count += 1 } END { print count + 0 }'
}

first_free_gpu() {
  local apps index uuid used
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  while IFS=, read -r index uuid used; do
    index=${index//[[:space:]]/}
    uuid=${uuid//[[:space:]]/}
    used=${used//[[:space:]]/}
    [[ "$index" =~ ^[0-7]$ && "$used" =~ ^[0-9]+$ ]] || continue
    (( used <= 2048 )) || continue
    grep -Fq "$uuid" <<< "$apps" && continue
    printf '%s\n' "$index"
    return 0
  done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
  return 1
}

printf 'status=waiting\nmax_active_roots=%s\nstarted_at=%s\n' \
  "$MAX_ACTIVE_ROOTS" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/QUEUE.txt"

while :; do
  if [[ -s "$OUT/COMPLETED.txt" ]]; then
    if quality_ready; then
      printf 'status=already_complete\nchecked_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/COMPLETED.txt"
      exit 0
    fi
    printf 'status=finished_without_main_table_metrics\nchecked_at=%s\n' "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/FAILED.txt"
    exit 3
  fi
  active=$(active_experiment_roots)
  gpu=$(first_free_gpu || true)
  if [[ "$active" =~ ^[0-9]+$ ]] && (( active < MAX_ACTIVE_ROOTS )) && [[ -n "$gpu" ]]; then
    # Recheck both conditions just before launch so this queue does not claim a
    # card that became occupied while another experiment was finishing.
    active=$(active_experiment_roots)
    gpu=$(first_free_gpu || true)
    if [[ "$active" =~ ^[0-9]+$ ]] && (( active < MAX_ACTIVE_ROOTS )) && [[ -n "$gpu" ]]; then
      if [[ -s "$OUT/FAILED.txt" ]]; then
        archive="$OUT/FAILED_previous_attempt_$(date +%Y%m%d-%H%M%S).txt"
        mv "$OUT/FAILED.txt" "$archive"
        printf 'archived_previous_failure=%s\n' "$archive" >> "$QUEUE_ROOT/QUEUE.txt"
      fi
      printf 'status=dispatched\ngpu=%s\nactive_roots_before_launch=%s\nlabel=%s\nstarted_at=%s\n' \
        "$gpu" "$active" "$LABEL" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
      printf 'stage=quality_resume\nactive_gpu_list=%s\n' "$gpu" > "$QUEUE_ROOT/runner.stage"
      QWEN3_32B_RESUME_QUALITY=1 bash "$RUNNER" "$gpu" 0.35 0.60 "$LABEL" \
        "$ANCHOR_STAMP" "$SELECTOR_STAMP" "$QUEUE_ROOT/runner.stage" \
        > "$QUEUE_ROOT/resume.log" 2>&1 &
      runner_pid=$!
      printf 'runner_pid=%s\n' "$runner_pid" >> "$QUEUE_ROOT/DISPATCHED.txt"
      set +e
      wait "$runner_pid"
      rc=$?
      set -e
      if [[ -s "$OUT/COMPLETED.txt" ]] && quality_ready; then
        printf 'status=completed\nrunner_exit_code=%s\ncompleted_at=%s\nquality_summary=%s\n' \
          "$rc" "$(date --iso-8601=seconds)" "$OUT/quality/result_summary.json" > "$QUEUE_ROOT/COMPLETED.txt"
        exit 0
      fi
      if [[ -s "$OUT/COMPLETED.txt" ]]; then
        printf 'status=finished_without_main_table_metrics\nrunner_exit_code=%s\nfinished_at=%s\n' \
          "$rc" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/FAILED.txt"
        exit 3
      fi
      printf 'status=failed\nrunner_exit_code=%s\nfailed_at=%s\noutput=%s\n' \
        "$rc" "$(date --iso-8601=seconds)" "$OUT" > "$QUEUE_ROOT/FAILED.txt"
      exit 1
    fi
  fi
  sleep 30
done
