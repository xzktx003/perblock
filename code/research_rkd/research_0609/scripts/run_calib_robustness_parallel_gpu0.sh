#!/usr/bin/env bash
# High-throughput calib robustness on GPU0: 2× quant workers + 3× eval overlap.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/xhquant_22/bin/python
GPU="${1:-0}"
MAX_QUANT="${MAX_QUANT_JOBS:-3}"
LOG="$ROOT/logs/calib_parallel_gpu${GPU}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

export CUDA_VISIBLE_DEVICES="$GPU"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"

CALIB_DATA="$WORKSPACE_ROOT/research/research_0528/exp1_biased_calib/data"
QUANT_MSE="$WORKSPACE_ROOT/research_rkd/research_0518/scripts/quantize_with_objective.py"
QUANT_LOQ="$ROOT/scripts/quantize_loq.py"
MERGE="$ROOT/scripts/merge_last_block.py"

COMMON_QUANT=(
  --model /data01/datasets/Qwen3-8B
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200
  --batch-size 8 --device-map 0 --trust-remote-code --force-llm-mode
)
COMMON_LOQ=(
  "${COMMON_QUANT[@]}"
  --topk 64 --num-positions 32
  --lr-scheduler cosine --eta-min-ratio 0.05 --gamma-cos 0.1
)

quant_mse() {
  local suffix="$1" dataset="$2" out="$3"
  [[ -f "$out/mse/config.json" ]] && { log "skip mse ${suffix}"; return 0; }
  log "quant W4-MSE (${suffix})"
  "$PY" "$QUANT_MSE" --output-dir "$out/mse" --dataset "${dataset}:concat=True" \
    --objective mse "${COMMON_QUANT[@]}" >> "$ROOT/logs/quant_${suffix}_mse_gpu${GPU}.log" 2>&1
}

quant_tail() {
  local suffix="$1" dataset="$2" out="$3"
  [[ -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]] && { log "skip tail ${suffix}"; return 0; }
  log "quant ③ (${suffix})"
  "$PY" "$QUANT_LOQ" --output-dir "$out/abl_tail_a2_mse_last_band_fkl" \
    --dataset "${dataset}:concat=True" --middle-objective H0_mse --last-objective band_rkl_kl_joint \
    --last-lr-alpha 0.5 --lambda-fwd-kl 0.1 --experiment-name "abl_tail_a2_${suffix}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${suffix}_tail_a2_gpu${GPU}.log" 2>&1
}

quant_mid() {
  local suffix="$1" dataset="$2" out="$3"
  [[ -f "$out/abl_mid_h3_huber/config.json" ]] && { log "skip mid ${suffix}"; return 0; }
  log "quant ④ (${suffix})"
  "$PY" "$QUANT_LOQ" --output-dir "$out/abl_mid_h3_huber" \
    --dataset "${dataset}:concat=True" --middle-objective H3_huber --last-objective mse \
    --last-lr-alpha 0.5 --huber-delta 1.0 --experiment-name "abl_mid_h3_${suffix}" \
    "${COMMON_LOQ[@]}" >> "$ROOT/logs/quant_${suffix}_mid_h3_gpu${GPU}.log" 2>&1
}

do_merge() {
  local suffix="$1" out="$2"
  [[ -f "$out/loq_huber_last_band/config.json" ]] && return 0
  [[ -f "$out/abl_mid_h3_huber/config.json" && -f "$out/abl_tail_a2_mse_last_band_fkl/config.json" ]] || return 0
  log "merge ⑤ (${suffix})"
  "$PY" "$MERGE" --middle "$out/abl_mid_h3_huber" --last "$out/abl_tail_a2_mse_last_band_fkl" \
    --out "$out/loq_huber_last_band" >> "$LOG" 2>&1
}

run_quant_job() {
  local suffix="$1" dataset="$2" stage="$3"
  local out="$ROOT/results/qwen3_8b/bit4/models_calib_${suffix}"
  mkdir -p "$out"
  case "$stage" in
    mse) quant_mse "$suffix" "$dataset" "$out" ;;
    tail) quant_tail "$suffix" "$dataset" "$out" ;;
    mid) quant_mid "$suffix" "$dataset" "$out" ;;
    merge) do_merge "$suffix" "$out" ;;
  esac
}

# Interleave calib sets so arabic starts alongside gsm8k remainder.
QUANT_QUEUE=()
add_if_missing() {
  local suffix="$1" dataset="$2" stage="$3" marker="$4"
  local out="$ROOT/results/qwen3_8b/bit4/models_calib_${suffix}"
  [[ -f "$out/${marker}" ]] || QUANT_QUEUE+=("${suffix}|${dataset}|${stage}")
}
for stage in mse tail mid; do
  for suffix in gsm8k_math arabic; do
    ds="$CALIB_DATA/${suffix/_math/}_calib.jsonl"
    [[ "$suffix" == "gsm8k_math" ]] && ds="$CALIB_DATA/gsm8k_math_calib.jsonl"
    [[ "$suffix" == "arabic" ]] && ds="$CALIB_DATA/arabic_calib.jsonl"
    case "$stage" in
      mse) add_if_missing "$suffix" "$ds" mse "mse/config.json" ;;
      tail) add_if_missing "$suffix" "$ds" tail "abl_tail_a2_mse_last_band_fkl/config.json" ;;
      mid) add_if_missing "$suffix" "$ds" mid "abl_mid_h3_huber/config.json" ;;
    esac
  done
done
for suffix in gsm8k_math arabic; do
  add_if_missing "$suffix" "_" merge "loq_huber_last_band/config.json"
done

log "parallel pipeline gpu=$GPU pending_quants=${#QUANT_QUEUE[@]} max_quant=$MAX_QUANT"

# Kick off eval for any ready checkpoints immediately (3-way parallel).
if [[ -f "$ROOT/results/qwen3_8b/bit4/models_calib_gsm8k_math/mse/config.json" ]]; then
  log "background eval burst (ready models)"
  nohup bash "$ROOT/scripts/run_parallel_eval_calib_gpu0.sh" "$GPU" \
    >> "$ROOT/logs/parallel_eval_calib_burst.log" 2>&1 &
fi

# 2-wide quant pool with wait -n (bash 5+).
IDX=0
RUNNING=0
FAIL=0
while [[ "$IDX" -lt "${#QUANT_QUEUE[@]}" || "$RUNNING" -gt 0 ]]; do
  while [[ "$RUNNING" -lt "$MAX_QUANT" && "$IDX" -lt "${#QUANT_QUEUE[@]}" ]]; do
    IFS='|' read -r suffix dataset stage <<<"${QUANT_QUEUE[$IDX]}"
    IDX=$((IDX + 1))
    log "launch quant ${suffix}/${stage}"
    ( run_quant_job "$suffix" "$dataset" "$stage" ) &
    RUNNING=$((RUNNING + 1))
  done
  [[ "$RUNNING" -eq 0 ]] && break
  if ! wait -n; then
    FAIL=1
    log "WARN: a quant worker exited non-zero"
  fi
  RUNNING=$((RUNNING - 1))
done
[[ "$FAIL" -eq 0 ]] || log "WARN: some quant jobs failed"

for suffix in gsm8k_math arabic; do
  do_merge "$suffix" "$ROOT/results/qwen3_8b/bit4/models_calib_${suffix}"
done

log "final eval sweep (3-way parallel)"
bash "$ROOT/scripts/run_parallel_eval_calib_gpu0.sh" "$GPU" >> "$LOG" 2>&1

"$PY" "$ROOT/scripts/build_downstream_table.py" | tee -a "$LOG"
"$PY" "$ROOT/scripts/update_report_downstream.py" 2>&1 | tee -a "$LOG" || true
log "calib parallel pipeline done"
