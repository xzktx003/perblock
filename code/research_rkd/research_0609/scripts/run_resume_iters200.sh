#!/usr/bin/env bash
# Resume iters=200 pipeline from current artifacts (skip finished quant/figures).
# Launch: setsid -f bash scripts/run_resume_iters200.sh >> logs/resume_iters200_nohup.log 2>&1 &
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
GPUS=(0)
PIDFILE="$ROOT/logs/resume_iters200.pid"
LOCKFILE="$ROOT/logs/resume_iters200.lock"
LOG="$ROOT/logs/resume_iters200.log"
POLL_SEC="${POLL_SEC:-90}"
export MAX_EVAL_JOBS="${MAX_EVAL_JOBS:-2}"
# shellcheck source=gpu_utils.sh
source "$ROOT/scripts/gpu_utils.sh"

log() { echo "[$(date '+%F %T')] $*"; }

exec 9>"$LOCKFILE"
if ! flock -n 9; then
  echo "[$(date '+%F %T')] resume lock held" >>"$LOG"
  exit 0
fi

echo $$ >"$PIDFILE"
exec >>"$LOG" 2>&1
trap 'log "resume signal"; rm -f "$PIDFILE"; exit 0' HUP INT TERM

log "=== resume iters=200 pid=$$ gpus=${GPUS[*]} ==="

run_parallel_eval_scope() {
  local model="$1" scope="$2"
  for gpu in "${GPUS[@]}"; do
    bash "$ROOT/scripts/run_parallel_eval_model.sh" "$model" "$scope" "$gpu" &
  done
  wait || true
}

launch_eval_round() {
  local model="$1" scope="$2"
  local pattern="evaluate_full_tasks.py.*${model}"
  [[ "$scope" == "calib" ]] && pattern="evaluate_full_tasks.py.*models_calib_"
  for gpu in "${GPUS[@]}"; do
    ne="$(running_evals_on_gpu "$gpu" "$pattern")"
    ne="${ne:-0}"
    if [[ "$ne" -lt "$MAX_EVAL_JOBS" ]]; then
      log "launch ${model} ${scope} eval gpu=$gpu (running=$ne)"
      bash "$ROOT/scripts/run_parallel_eval_model.sh" "$model" "$scope" "$gpu" &
    fi
  done
}

wait_pile_eval_done() {
  local model="$1"
  local eval_dir="$ROOT/results/${model}/bit4"
  local keys=(w4_mse w4_loq_abl_tail_a2_mse_last_band_fkl w4_loq_abl_mid_h3_huber w4_loq_loq_huber_last_band)
  while true; do
    launch_eval_round "$model" pile
    ok=0
    for k in "${keys[@]}"; do
      f="$eval_dir/eval.partial.${k}.json"
      [[ -f "$f" ]] || continue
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
    [[ "$ok" -eq 4 ]] && { log "${model} pile eval complete"; return 0; }
    log "${model} pile eval ${ok}/4"
    sleep "$POLL_SEC"
  done
}

wait_calib_eval_done() {
  local model="$1"
  while true; do
    launch_eval_round "$model" calib
    if "$PY" - <<PY
import json, sys
from pathlib import Path
model = "$model"
bit4 = Path("results") / model / "bit4"
tasks = ["agieval","mmlu","gsm8k","bbh","truthfulqa_mc2","arc_challenge","mathqa"]
for suf in ("gsm8k_math", "arabic"):
    for v in ("abl_tail_a2_mse_last_band_fkl", "abl_mid_h3_huber", "loq_huber_last_band"):
        key = f"w4_loq_{suf}_{v}"
        f = bit4 / f"eval.partial.{key}.json"
        if not f.exists():
            sys.exit(1)
        tm = json.loads(f.read_text()).get("results", {}).get(key, {}).get("task_metrics", {})
        if not all(t in tm for t in tasks):
            sys.exit(1)
sys.exit(0)
PY
    then
      log "${model} calib eval complete"
      return 0
    fi
    log "${model} calib eval waiting..."
    sleep "$POLL_SEC"
  done
}

quant_done() {
  local model="$1"
  local d="$ROOT/results/${model}/bit4/models"
  [[ -f "$d/mse/config.json" && -f "$d/loq_huber_last_band/config.json" ]]
}

run_9b_quant() {
  log "=== Qwen3.5-9B quant (GPU0+GPU7) ==="
  if quant_done qwen35_9b; then
    log "9B pile quant exists — skip"
  else
    bash "$ROOT/scripts/run_loq_pile_pipeline.sh" qwen35_9b 0 &
    local q0=$!
    bash "$ROOT/scripts/run_loq_pile_aux_gpu7.sh" qwen35_9b || log "WARN 9B aux"
    wait "$q0" || log "WARN 9B pile quant"
  fi
  if [[ -f "$ROOT/results/qwen35_9b/bit4/models_calib_gsm8k_math/mse/config.json" ]]; then
    log "9B calib quant exists — skip"
  else
    SKIP_ARABIC_LOQ_ON_MAIN=1 bash "$ROOT/scripts/run_model_calib_pipeline.sh" qwen35_9b 0 &
    local c0=$!
    bash "$ROOT/scripts/run_model_calib_aux_gpu7.sh" qwen35_9b || log "WARN 9B calib aux"
    wait "$c0" || log "WARN 9B calib quant"
  fi
}

cd "$ROOT"

# 8B: quant+figures done — eval + report
log "=== Qwen3-8B pile eval ==="
wait_pile_eval_done qwen3_8b

log "=== Qwen3-8B calib eval ==="
wait_calib_eval_done qwen3_8b

"$PY" "$ROOT/scripts/build_downstream_table.py" || true
"$PY" "$ROOT/scripts/update_report_figures.py" || true
"$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b || true

# Qwen3.5-9B cancelled → LR ablation (see scripts/run_lr_ablation_master.sh)
log "=== skip Qwen3.5-9B (pivoted to LR ablation) ==="

if [[ -f "$ROOT/scripts/run_lr_ablation_master.sh" ]]; then
  log "=== LR ablation (chained) ==="
  bash "$ROOT/scripts/run_lr_ablation_master.sh" >>"$ROOT/logs/lr_ablation_master.log" 2>&1 || log "WARN lr ablation"
fi

log "=== final 8B report ==="
"$PY" "$ROOT/scripts/build_downstream_table.py" || true
"$PY" "$ROOT/scripts/update_report_figures.py" || true
"$PY" "$ROOT/scripts/update_report_full.py" --model qwen3_8b || true
"$PY" "$ROOT/scripts/collect_master_status.py" 2>/dev/null || "$PY" "$ROOT/scripts/collect_calib_status.py" || true

log "=== resume finished (LR ablation: run_lr_ablation_master.sh) ==="
rm -f "$PIDFILE"
