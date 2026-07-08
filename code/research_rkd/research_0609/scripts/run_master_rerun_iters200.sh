#!/usr/bin/env bash
# Full iters=200 rerun: 8B pile→calib→eval→report → 9B same. GPU0+GPU7.
# Launch: setsid -f bash scripts/run_master_rerun_iters200.sh >> logs/rerun_iters200_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPUS=(0)
PIDFILE="$ROOT/logs/master_rerun_iters200.pid"
LOCKFILE="$ROOT/logs/master_rerun_iters200.lock"
LOG="$ROOT/logs/master_rerun_iters200.log"
POLL_SEC="${POLL_SEC:-120}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-2}"
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"

log() { echo "[$(date '+%F %T')] $*"; }

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] rerun lock held" >>"$LOG"
  exit 0
fi

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1
trap 'log "rerun master signal"; rm -f "$PIDFILE"; exit 0' HUP INT TERM

log "=== iters=200 full rerun started pid=$$ gpus=${GPUS[*]} ==="

run_parallel_eval_scope() {
  local model="$1" scope="$2"
  for gpu in "${GPUS[@]}"; do
    bash "$ROOT/scripts/run_parallel_eval_model.sh" "$model" "$scope" "$gpu" &
  done
  wait || true
}

wait_pile_eval_done() {
  local model="$1"
  local eval_dir="$ROOT/results/${model}/bit4"
  local keys=(w4_mse w4_loq_abl_tail_a2_mse_last_band_fkl w4_loq_abl_mid_h3_huber w4_loq_loq_huber_last_band)
  while true; do
    ok=0
    for k in "${keys[@]}"; do
      f="$eval_dir/eval.partial.${k}.json"
      if [[ ! -f "$f" ]]; then continue; fi
      if "$PY" - <<PY
import json, sys
from pathlib import Path
tasks = "agieval,mmlu,gsm8k,bbh,truthfulqa_mc2,arc_challenge,mathqa".split(",")
d = json.loads(Path("$f").read_text())
tm = d.get("results", {}).get("$k", {}).get("task_metrics", {})
sys.exit(0 if all(t in tm for t in tasks) else 1)
PY
      then ok=$((ok + 1)); fi
    done
    [[ "$ok" -eq 4 ]] && break
    log "${model} pile eval progress ${ok}/4"
    sleep "$POLL_SEC"
  done
}

wait_calib_eval_done() {
  local model="$1"
  while ! "$PY" - <<PY
import json, sys
from pathlib import Path
model = "$model"
bit4 = Path("results") / model / "bit4"
tasks = ["agieval","mmlu","gsm8k","bbh","truthfulqa_mc2","arc_challenge","mathqa"]
for suf in ("gsm8k_math", "arabic"):
    for v in ("mse", "abl_tail_a2_mse_last_band_fkl", "abl_mid_h3_huber", "loq_huber_last_band"):
        key = f"w4_mse_{suf}" if v == "mse" else f"w4_loq_{suf}_{v}"
        f = bit4 / f"eval.partial.{key}.json"
        if not f.exists():
            sys.exit(1)
        tm = json.loads(f.read_text()).get("results", {}).get(key, {}).get("task_metrics", {})
        if not all(t in tm for t in tasks):
            sys.exit(1)
sys.exit(0)
PY
  do
    for gpu in "${GPUS[@]}"; do
      ne="$(running_evals_on_gpu "$gpu" "evaluate_full_tasks.py.*models_calib_")"
      if [[ "${ne:-0}" -lt "$MAX_EVAL_JOBS" ]]; then
        bash "$ROOT/scripts/run_parallel_eval_calib_gpu0.sh" "$gpu" 2>/dev/null || true
      fi
    done
    # model-agnostic calib eval uses qwen3_8b paths in calib script; for 9B use parallel_eval_model calib
    if [[ "$model" == "qwen35_9b" ]]; then
      run_parallel_eval_scope qwen35_9b calib &
    fi
    log "${model} calib eval waiting..."
    sleep "$POLL_SEC"
  done
}

run_figures_8b() {
  log "=== Qwen3-8B §3+§4 distribution figures (GPU7) ==="
  bash "$ROOT/scripts/run_blockwise_overlap_section3.sh" 7 || log "WARN blockwise figures"
  bash "$ROOT/scripts/run_update_distribution_figures.sh" 7 || log "WARN L35 figures"
}

run_8b() {
  log "=== Qwen3-8B pile quant (GPU0+GPU7 aux) ==="
  bash "$ROOT/scripts/run_loq_pile_pipeline.sh" qwen3_8b 0 &
  local q0=$!
  bash "$ROOT/scripts/run_loq_pile_aux_gpu7.sh" qwen3_8b || log "WARN 8B aux quant"
  wait "$q0" || log "WARN 8B pile quant"

  run_figures_8b

  log "=== Qwen3-8B calib quant ==="
  SKIP_ARABIC_LOQ_ON_MAIN=1 bash "$ROOT/scripts/run_model_calib_pipeline.sh" qwen3_8b 0 &
  local c0=$!
  bash "$ROOT/scripts/run_model_calib_aux_gpu7.sh" qwen3_8b || log "WARN 8B calib aux"
  wait "$c0" || log "WARN 8B calib quant"

  log "=== Qwen3-8B pile eval ==="
  run_parallel_eval_scope qwen3_8b pile
  wait_pile_eval_done qwen3_8b

  log "=== Qwen3-8B calib eval ==="
  run_parallel_eval_scope qwen3_8b calib
  wait_calib_eval_done qwen3_8b

  "$PY" "$ROOT/scripts/build_downstream_table.py" || true
  "$PY" "$ROOT/scripts/update_report_figures.py" || true
  "$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b || true
}

run_9b() {
  log "=== Qwen3.5-9B pile quant ==="
  bash "$ROOT/scripts/run_loq_pile_pipeline.sh" qwen35_9b 0 &
  local q0=$!
  bash "$ROOT/scripts/run_loq_pile_aux_gpu7.sh" qwen35_9b || log "WARN 9B aux quant"
  wait "$q0" || log "WARN 9B pile quant"

  log "=== Qwen3.5-9B calib quant ==="
  SKIP_ARABIC_LOQ_ON_MAIN=1 bash "$ROOT/scripts/run_model_calib_pipeline.sh" qwen35_9b 0 &
  local c0=$!
  bash "$ROOT/scripts/run_model_calib_aux_gpu7.sh" qwen35_9b || log "WARN 9B calib aux"
  wait "$c0" || log "WARN 9B calib quant"

  log "=== Qwen3.5-9B pile eval ==="
  run_parallel_eval_scope qwen35_9b pile
  wait_pile_eval_done qwen35_9b

  log "=== Qwen3.5-9B calib eval ==="
  run_parallel_eval_scope qwen35_9b calib
  wait_calib_eval_done qwen35_9b
}

cd "$ROOT"
run_8b
run_9b

log "=== final report ==="
"$PY" "$ROOT/scripts/build_downstream_table.py" || true
"$PY" "$ROOT/scripts/update_report_figures.py" || true
"$PY" "$ROOT/scripts/update_report_full.py" --all || true
"$PY" "$ROOT/scripts/collect_master_status.py" || true
log "=== iters=200 full rerun finished ==="
rm -f "$PIDFILE"
