#!/usr/bin/env bash
set -euo pipefail

# Retry only the six conditions whose first pass hit a shared-GPU OOM.
# Conditions are serial and acquire a capacity-safe physical GPU immediately
# before each runner/quality pair; no existing process is killed or preempted.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
umask 022

WAIT_SECONDS="${WAIT_SECONDS:-1800}"
MIN_FREE_MB="${MIN_FREE_MB:-56000}"
MAX_PREEXISTING_USED_MB="${MAX_PREEXISTING_USED_MB:-30000}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_ROOT="${OUT_ROOT:-$ROOT/code/research_propagation/results/spcr_icml_gap_matrix_retry_missing_${STAMP}}"
TMP_ROOT="${TMP_ROOT:-/tmp/perblock_spcr_retry_missing_${STAMP}}"
LOG="$OUT_ROOT/missing.log"
mkdir -p "$OUT_ROOT" "$TMP_ROOT"
chmod u+rwx "$OUT_ROOT" "$TMP_ROOT" 2>/dev/null || true
exec > >(tee -a "$LOG") 2>&1

SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
MECH_SELECTOR="$ROOT/code/research_propagation/results/rcca_risk_precert_qwen3_8b_20260927-230620/frozen/selector.json"
Q14_SOURCE="/data01/datasets/Qwen3-14B"
Q14_ANCHOR="$ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
Q14_SELECTOR="$ROOT/code/research_propagation/results/meta_calibration_qwen_lomo_20260927/loo_qwen3_14b/fused_train_selector_v2.json"
LLAMA_SOURCE="/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct"
LLAMA_ANCHOR="$ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
LLAMA_SELECTOR="$ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_llama31_8b_20260928-0000/frozen/selector.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f029cd18ddd04fe05fc8653a2/c4-validation.arrow"
# The path above is checked against the canonical cache path below.  Keeping
# the fallback avoids silently starting a run with a wrong dataset location.
if [[ ! -e "$C4_ARROW" ]]; then
  C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
fi

for path in "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" "$C4_ARROW"; do
  [[ -e "$path" ]] || { echo "missing required input: $path" >&2; exit 2; }
done

acquire_gpu() {
  local chosen=""
  while [[ -z "$chosen" ]]; do
    local best_free=-1
    for gpu in 0 1 2 3 4 5 6 7; do
      local used total free apps
      apps="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
      used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
      total="$(nvidia-smi -i "$gpu" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
      [[ "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]] || continue
      free=$((total - used))
      if [[ -z "$apps" && "$used" -le 1024 ]] || { [[ "$free" -ge "$MIN_FREE_MB" ]] && [[ "$used" -le "$MAX_PREEXISTING_USED_MB" ]]; }; then
        if (( free > best_free )); then
          chosen="$gpu"
          best_free="$free"
        fi
      fi
    done
    if [[ -z "$chosen" ]]; then
      echo "[$(date -Is)] no capacity-safe GPU; sleeping ${WAIT_SECONDS}s" >&2
      sleep "$WAIT_SECONDS"
    fi
  done
  printf '%s\n' "$chosen"
}

run_condition() {
  local label="$1" source="$2" anchor="$3" selector="$4" budget="$5" suffix="$6" model_key="$7" crossfit_flag="${8:-}"
  local run_dir="$OUT_ROOT/run_${label}"
  local quality_dir="$OUT_ROOT/quality_${label}"
  if [[ -f "$run_dir/frozen/freeze_manifest.json" && -f "$quality_dir/result_summary.json" ]]; then
    echo "[$(date -Is)] SKIP_ALREADY_COMPLETE $label"
    return 0
  fi
  local gpu
  gpu="$(acquire_gpu)"
  local tmp_dir="$TMP_ROOT/${label}_gpu${gpu}"
  mkdir -p "$tmp_dir/torch_extensions"
  chmod u+rwx "$tmp_dir" "$tmp_dir/torch_extensions" 2>/dev/null || true
  local crossfit_args=()
  if [[ "$crossfit_flag" == "--crossfit" ]]; then
    crossfit_args=(
      --dominance-calibration-mode cross_fold
      --dominance-calibration-folds 0,1
      --dominance-decision-folds 2,3
      --unified-crossfit-selection
    )
  fi
  echo "[$(date -Is)] START $label budget=$budget suffix=$suffix gpu=$gpu"
  nvidia-smi -i "$gpu" --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits > "$OUT_ROOT/selected_gpu_${label}.csv" || true
  nvidia-smi -i "$gpu" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT_ROOT/preexisting_${label}.csv" || true
  if ! CUDA_VISIBLE_DEVICES="$gpu" TMPDIR="$tmp_dir" TEMP="$tmp_dir" TMP="$tmp_dir" TORCH_EXTENSIONS_DIR="$tmp_dir/torch_extensions" python -u -m research_propagation.run_afs_cba_interruptible \
    --source "$source" --anchor "$anchor" --train-selector "$selector" --run-dir "$run_dir" \
    --lane "spcr_gap_${label}" --validation-folds 1,2,3,4 --min-folds 2 --candidate-limit "$budget" \
    --fixed-budget --bits 3 --group-size 128 --seqlen 2048 --anchor-proximal-weight 0.0 \
    --suffix-linear-weight "$suffix" --trust-remote-code "${crossfit_args[@]}" --execute; then
    echo "runner_failed label=$label" > "$run_dir.runner_failed"
    echo "[$(date -Is)] RUNNER_FAILED $label"
    return 0
  fi
  if ! CUDA_VISIBLE_DEVICES="$gpu" TMPDIR="$tmp_dir" TEMP="$tmp_dir" TMP="$tmp_dir" TORCH_EXTENSIONS_DIR="$tmp_dir/torch_extensions" python -u code/research_propagation/run_budget_control_quality.py \
    --source "$source" --anchor "$anchor" --source-run-dir "$run_dir" --lane "spcr_gap_${label}" \
    --run-dir "$quality_dir" --c4-arrow "$C4_ARROW" --model-key "$model_key" \
    --bitwidth-method "RAUBA-SPCR-gap-${label}-W3"; then
    echo "quality_failed label=$label" > "$quality_dir.quality_failed"
    echo "[$(date -Is)] QUALITY_FAILED $label"
    return 0
  fi
  echo "[$(date -Is)] DONE $label"
}

if [[ "${STRICT_ONLY:-0}" == "1" ]]; then
  run_condition q8_strict_crossfit "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 1.0 spcr_gap_qwen3_8b_strict_crossfit --crossfit
  run_condition q14_strict_crossfit "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 1.0 spcr_gap_qwen3_14b_strict_crossfit --crossfit
else
  run_condition q14_budget_b3 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 3 1.0 spcr_gap_qwen3_14b_budget_b3
  run_condition q14_budget_b4 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 4 1.0 spcr_gap_qwen3_14b_budget_b4
  run_condition q8_strict_crossfit "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 1.0 spcr_gap_qwen3_8b_strict_crossfit --crossfit
  run_condition q14_strict_crossfit "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 1.0 spcr_gap_qwen3_14b_strict_crossfit --crossfit
  run_condition llama_budget_b2 "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" 2 1.0 spcr_gap_llama31_8b_budget_b2
  run_condition llama_mech_suffix2 "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" 1 2.0 spcr_gap_llama31_8b_mech_suffix2
fi

echo "[$(date -Is)] MISSING_RETRY_COMPLETE output=$OUT_ROOT"
