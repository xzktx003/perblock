#!/usr/bin/env bash
set -euo pipefail

# Sequential, one-card SPCR gap experiments.
#
# This script waits for either a genuinely idle physical GPU or a capacity-safe
# card with enough free memory for the largest queued model.  It checks only
# once every 30 minutes, never kills a process, and uses only one physical card
# for this experiment.  Conditions remain serial; no seed ablation is included.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
# tmux servers on this host inherit umask 0117, which makes Python's nested
# tempfile.mkdtemp directories non-searchable (mode 600).  Use a standard
# private-by-default umask so PyTorch can create its generated helper module.
umask 022

WAIT_SECONDS="${WAIT_SECONDS:-1800}"
ALLOW_SHARED_GPU="${ALLOW_SHARED_GPU:-0}"
MIN_FREE_MB="${MIN_FREE_MB:-60000}"
MAX_PREEXISTING_USED_MB="${MAX_PREEXISTING_USED_MB:-20000}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_ROOT="${OUT_ROOT:-$ROOT/code/research_propagation/results/spcr_icml_gap_matrix_${STAMP}}"
LOG="$OUT_ROOT/matrix.log"
mkdir -p "$OUT_ROOT"
chmod u+rwx "$OUT_ROOT" 2>/dev/null || true
# PyTorch's import-time JIT helper creates a second private temporary
# directory.  Keeping that directory on the local tmp filesystem avoids the
# NFS/ACL permission failures seen when the result tree is used as TMPDIR.
TMP_ROOT="${TMP_ROOT:-/tmp/perblock_spcr_${STAMP}}"
mkdir -p "$TMP_ROOT"
chmod u+rwx "$TMP_ROOT" 2>/dev/null || true

SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
MECH_SELECTOR="$ROOT/code/research_propagation/results/rcca_risk_precert_qwen3_8b_20260927-230620/frozen/selector.json"
BUDGET_SELECTOR="$ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_qwen3_8b_soft3_hard4_20260928-1500/frozen/selector.json"
Q14_SOURCE="/data01/datasets/Qwen3-14B"
Q14_ANCHOR="$ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
Q14_SELECTOR="$ROOT/code/research_propagation/results/meta_calibration_qwen_lomo_20260927/loo_qwen3_14b/fused_train_selector_v2.json"
LLAMA_SOURCE="/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct"
LLAMA_ANCHOR="$ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
LLAMA_SELECTOR="$ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_llama31_8b_20260928-0000/frozen/selector.json"
Q4_SOURCE="/data01/datasets/Qwen3-4B-Instruct-2507"
Q4_ANCHOR="$ROOT/code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
Q4_SELECTOR="$ROOT/code/research_propagation/results/rauba_legacy_adapter_qwen3_4b_20260928/selector.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

exec > >(tee -a "$LOG") 2>&1

for path in "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" "$BUDGET_SELECTOR" "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" "$Q4_SOURCE" "$Q4_ANCHOR" "$Q4_SELECTOR" "$C4_ARROW"; do
  [[ -e "$path" ]] || { echo "missing required input: $path" >&2; exit 2; }
done

idle_gpu=""
while [[ -z "$idle_gpu" ]]; do
  best_free=-1
  for gpu in 0 1 2 3 4 5 6 7; do
    apps="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | sed '/^[[:space:]]*$/d' || true)"
    used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    total="$(nvidia-smi -i "$gpu" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || true)"
    if [[ ! "$used" =~ ^[0-9]+$ || ! "$total" =~ ^[0-9]+$ ]]; then
      continue
    fi
    free=$((total - used))
    idle_candidate=0
    if [[ -z "$apps" && "$used" -le 1024 ]]; then
      idle_candidate=1
    elif [[ "$ALLOW_SHARED_GPU" == "1" && "$free" -ge "$MIN_FREE_MB" && "$used" -le "$MAX_PREEXISTING_USED_MB" ]]; then
      idle_candidate=1
    fi
    if [[ "$idle_candidate" == "1" && "$free" -gt "$best_free" ]]; then
      idle_gpu="$gpu"
      best_free="$free"
    fi
  done
  if [[ -z "$idle_gpu" ]]; then
    echo "[$(date -Is)] no idle/capacity-safe GPU; sleeping ${WAIT_SECONDS}s" >&2
    sleep "$WAIT_SECONDS"
  fi
done

export CUDA_VISIBLE_DEVICES="$idle_gpu"
echo "[$(date -Is)] acquired physical GPU $idle_gpu; running serial matrix (shared=$ALLOW_SHARED_GPU)"
nvidia-smi -i "$idle_gpu" --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits > "$OUT_ROOT/selected_gpu_initial.csv" || true
nvidia-smi -i "$idle_gpu" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT_ROOT/selected_gpu_preexisting_processes.csv" || true

run_condition() {
  local label="$1" source="$2" anchor="$3" selector="$4" budget="$5" suffix="$6" proximal="$7" model_key="$8" crossfit_flag="${9:-}"
  local run_dir="$OUT_ROOT/run_${label}"
  local quality_dir="$OUT_ROOT/quality_${label}"
  local tmp_dir
  if [[ -f "$run_dir/frozen/freeze_manifest.json" && -f "$quality_dir/result_summary.json" ]]; then
    echo "[$(date -Is)] SKIP_ALREADY_COMPLETE $label"
    return 0
  fi
  tmp_dir="$(mktemp -d "$TMP_ROOT/${label}.XXXXXX")"
  chmod u+rwx "$tmp_dir"
  local torch_extensions_dir="$tmp_dir/torch_extensions"
  mkdir -p "$torch_extensions_dir"
  chmod u+rwx "$torch_extensions_dir"
  local crossfit_args=()
  if [[ "$crossfit_flag" == "--crossfit" ]]; then
    crossfit_args=(
      --dominance-calibration-mode cross_fold
      # Fold ids are zero-based inside the runner: validation folds 1--2 map
      # to 0,1 and folds 3--4 map to 2,3.  Using 3,4 leaves the fourth
      # decision fold unreachable and drops the packed candidate at export.
      --dominance-calibration-folds 0,1
      --dominance-decision-folds 2,3
      --unified-crossfit-selection
    )
  fi
  echo "[$(date -Is)] START $label budget=$budget suffix=$suffix proximal=$proximal"
  if ! TMPDIR="$tmp_dir" TEMP="$tmp_dir" TMP="$tmp_dir" TORCH_EXTENSIONS_DIR="$torch_extensions_dir" python -u -m research_propagation.run_afs_cba_interruptible \
    --source "$source" \
    --anchor "$anchor" \
    --train-selector "$selector" \
    --run-dir "$run_dir" \
    --lane "spcr_gap_${label}" \
    --validation-folds 1,2,3,4 \
    --min-folds 2 \
    --candidate-limit "$budget" \
    --fixed-budget \
    --bits 3 \
    --group-size 128 \
    --seqlen 2048 \
    --anchor-proximal-weight "$proximal" \
    --suffix-linear-weight "$suffix" \
    --trust-remote-code \
    "${crossfit_args[@]}" \
    --execute; then
    echo "runner_failed label=$label" > "$run_dir.runner_failed"
    echo "[$(date -Is)] RUNNER_FAILED $label"
    return 0
  fi

  if ! TMPDIR="$tmp_dir" TEMP="$tmp_dir" TMP="$tmp_dir" TORCH_EXTENSIONS_DIR="$torch_extensions_dir" python -u code/research_propagation/run_budget_control_quality.py \
    --source "$source" \
    --anchor "$anchor" \
    --source-run-dir "$run_dir" \
    --lane "spcr_gap_${label}" \
    --run-dir "$quality_dir" \
    --c4-arrow "$C4_ARROW" \
    --model-key "$model_key" \
    --bitwidth-method "RAUBA-SPCR-gap-${label}-W3"
  then
    echo "quality_failed label=$label" > "$quality_dir.quality_failed"
    echo "[$(date -Is)] QUALITY_FAILED $label"
    return 0
  fi
  echo "[$(date -Is)] DONE $label"
}

# Mechanism controls: identical model, queue, budget, and CIRS protocol.
run_condition q8_mech_nosuffix "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 0.0 0.0 spcr_gap_qwen3_8b_mech_nosuffix
run_condition q8_mech_anchorprox "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 0.0 1.0 spcr_gap_qwen3_8b_mech_anchorprox
run_condition q8_mech_suffix05 "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 0.5 0.0 spcr_gap_qwen3_8b_mech_suffix05
run_condition q8_mech_suffix2 "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 2.0 0.0 spcr_gap_qwen3_8b_mech_suffix2

# Multi-budget SPCR curve on a queue with four pre-registered eligible blocks.
run_condition q8_budget_b1 "$SOURCE" "$ANCHOR" "$BUDGET_SELECTOR" 1 1.0 0.0 spcr_gap_qwen3_8b_budget_b1
run_condition q8_budget_b2 "$SOURCE" "$ANCHOR" "$BUDGET_SELECTOR" 2 1.0 0.0 spcr_gap_qwen3_8b_budget_b2
run_condition q8_budget_b3 "$SOURCE" "$ANCHOR" "$BUDGET_SELECTOR" 3 1.0 0.0 spcr_gap_qwen3_8b_budget_b3
run_condition q8_budget_b4 "$SOURCE" "$ANCHOR" "$BUDGET_SELECTOR" 4 1.0 0.0 spcr_gap_qwen3_8b_budget_b4

# Qwen3-14B mechanism controls and multi-budget curve.
run_condition q14_mech_nosuffix "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 0.0 0.0 spcr_gap_qwen3_14b_mech_nosuffix
run_condition q14_mech_anchorprox "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 0.0 1.0 spcr_gap_qwen3_14b_mech_anchorprox
run_condition q14_mech_suffix05 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 0.5 0.0 spcr_gap_qwen3_14b_mech_suffix05
run_condition q14_mech_suffix2 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 2.0 0.0 spcr_gap_qwen3_14b_mech_suffix2
run_condition q14_budget_b1 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 1.0 0.0 spcr_gap_qwen3_14b_budget_b1
run_condition q14_budget_b2 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 2 1.0 0.0 spcr_gap_qwen3_14b_budget_b2
run_condition q14_budget_b3 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 3 1.0 0.0 spcr_gap_qwen3_14b_budget_b3
run_condition q14_budget_b4 "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 4 1.0 0.0 spcr_gap_qwen3_14b_budget_b4

# Strict disjoint calibration/decision folds on both Qwen scales.
run_condition q8_strict_crossfit "$SOURCE" "$ANCHOR" "$MECH_SELECTOR" 1 1.0 0.0 spcr_gap_qwen3_8b_strict_crossfit --crossfit
run_condition q14_strict_crossfit "$Q14_SOURCE" "$Q14_ANCHOR" "$Q14_SELECTOR" 1 1.0 0.0 spcr_gap_qwen3_14b_strict_crossfit --crossfit

# Cross-architecture and compatibility checks.
run_condition llama_budget_b2 "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" 2 1.0 0.0 spcr_gap_llama31_8b_budget_b2
run_condition llama_mech_nosuffix "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" 1 0.0 0.0 spcr_gap_llama31_8b_mech_nosuffix
run_condition llama_mech_suffix2 "$LLAMA_SOURCE" "$LLAMA_ANCHOR" "$LLAMA_SELECTOR" 1 2.0 0.0 spcr_gap_llama31_8b_mech_suffix2
run_condition q4_legacy_spcr "$Q4_SOURCE" "$Q4_ANCHOR" "$Q4_SELECTOR" 1 1.0 0.0 spcr_gap_qwen3_4b_legacy_spcr

python -u code/research_propagation/summarize_spcr_gap_matrix.py --root "$OUT_ROOT"
python -u code/research_propagation/audit_spcr_icml_gap_matrix.py --root "$OUT_ROOT"
echo "[$(date -Is)] MATRIX_COMPLETE output=$OUT_ROOT"
