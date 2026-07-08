#!/usr/bin/env bash
# Master pipeline: GPU0 + GPU7 — 8B calib eval → 8B report → 9B full LOQ → final report.
# Launch: setsid -f bash scripts/run_master_persistent_gpu0.sh >> logs/master_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPUS=(0)
GPU=0
AUX_GPU=7
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"
PIDFILE="$ROOT/logs/master_persistent_gpu0.pid"
LOCKFILE="$ROOT/logs/master_persistent_gpu0.lock"
LOG="$ROOT/logs/master_persistent_gpu0.log"
POLL_SEC="${POLL_SEC:-120}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-2}"

log() { echo "[$(date '+%F %T')] $*"; }

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] master lock held — exit" >>"$LOG"
  exit 0
fi

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1
trap 'log "master received signal"; rm -f "$PIDFILE"; exit 0' HUP INT TERM

log "master pipeline started pid=$$ gpus=${GPUS[*]}"

calib8_done() {
  "$PY" - <<'PY'
import json
from pathlib import Path
s = json.loads(Path("STATUS.json").read_text())
p = s.get("calib_progress", {})
for suf in ("gsm8k_math", "arabic"):
    for v in ("mse", "abl_tail_a2_mse_last_band_fkl", "abl_mid_h3_huber", "loq_huber_last_band"):
        if not p.get(suf, {}).get(v, {}).get("eval_complete"):
            raise SystemExit(1)
raise SystemExit(0)
PY
}

launch_calib_eval_gpu() {
  local gpu="$1"
  local ne
  ne="$(running_evals_on_gpu "$gpu" 'evaluate_full_tasks.py.*models_calib_')"
  ne="${ne:-0}"
  if [[ "$ne" -lt "$MAX_EVAL_JOBS" ]]; then
    log "launch 8B calib eval round gpu=$gpu (running=$ne)"
    bash "$ROOT/scripts/run_parallel_eval_calib_gpu0.sh" "$gpu" || log "WARN calib eval gpu=$gpu"
  else
    log "8B calib eval gpu=$gpu saturated n=$ne"
  fi
}

wait_calib8() {
  log "=== phase A: Qwen3-8B calib eval (GPU0+GPU7) ==="
  while ! calib8_done 2>/dev/null; do
    for gpu in "${GPUS[@]}"; do
      launch_calib_eval_gpu "$gpu" &
    done
    wait || true
    "$PY" "$ROOT/scripts/collect_calib_status.py" || true
    sleep "$POLL_SEC"
  done
  log "8B calib eval complete"
}

run_parallel_eval_scope() {
  local model="$1" scope="$2"
  for gpu in "${GPUS[@]}"; do
    bash "$ROOT/scripts/run_parallel_eval_model.sh" "$model" "$scope" "$gpu" &
  done
  wait || true
}

run_qwen35_full() {
  log "=== phase C: Qwen3.5-9B pile quant (GPU0) + aux quant (GPU7) ==="
  bash "$ROOT/scripts/run_loq_pile_pipeline.sh" qwen35_9b "$GPU" &
  local q0=$!
  bash "$ROOT/scripts/run_loq_pile_aux_gpu7.sh" qwen35_9b || log "WARN 9B aux quant gpu7"
  wait "$q0" || log "WARN 9B pile quant gpu0"

  log "=== phase D: Qwen3.5-9B pile eval (GPU0+GPU7) ==="
  run_parallel_eval_scope qwen35_9b pile

  log "=== phase E: Qwen3.5-9B calib quant (GPU0 gsm8k+ar-mse / GPU7 ar-loq) ==="
  SKIP_ARABIC_LOQ_ON_MAIN=1 bash "$ROOT/scripts/run_model_calib_pipeline.sh" qwen35_9b "$GPU" &
  local c0=$!
  bash "$ROOT/scripts/run_model_calib_aux_gpu7.sh" qwen35_9b || log "WARN 9B calib aux gpu7"
  wait "$c0" || log "WARN 9B calib quant gpu0"

  log "=== phase F: Qwen3.5-9B calib eval (GPU0+GPU7) ==="
  run_parallel_eval_scope qwen35_9b calib
}

cd "$ROOT"
wait_calib8

log "=== phase B: Qwen3-8B full report ==="
"$PY" "$ROOT/scripts/build_downstream_table.py" || true
"$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b || true

run_qwen35_full

log "=== phase G: final report (8B + 9B) ==="
"$PY" "$ROOT/scripts/build_downstream_table.py" || true
"$PY" "$ROOT/scripts/update_report_full.py" --all || true
"$PY" "$ROOT/scripts/collect_master_status.py" || true

log "master pipeline finished"
rm -f "$PIDFILE"
