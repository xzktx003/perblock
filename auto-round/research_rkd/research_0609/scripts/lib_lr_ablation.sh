#!/usr/bin/env bash
# LR ablation presets (Qwen3-8B pile-10k). Source after lib_model.sh.
# Middle peak lr list; last peak = middle * LAST_LR_ALPHA (default 0.5, same as Band-RKL runs).

LR_ABLATION_MODEL="${LR_ABLATION_MODEL:-qwen3_8b}"
LAST_LR_ALPHA="${LAST_LR_ALPHA:-0.5}"

# Middle peak lr values (baseline 0.005 = 1/iters @ iters=200).
LR_MIDDLE_PEAKS=(0.0025 0.005 0.01 0.025 0.05)

lr_ablation_tag() {
  local middle="$1"
  printf "middle%.4f" "$middle"
}

lr_ablation_root() {
  echo "$ROOT/results/${LR_ABLATION_MODEL}/lr_ablation"
}

lr_ablation_bit4() {
  local middle="$1"
  echo "$(lr_ablation_root)/$(lr_ablation_tag "$middle")"
}

lr_ablation_models() {
  echo "$(lr_ablation_bit4 "$1")/models"
}

lr_ablation_models_arabic() {
  echo "$(lr_ablation_bit4 "$1")/models_calib_arabic"
}

lr_ablation_arabic_dataset() {
  echo "${CALIB_DATA}/arabic_calib.jsonl:concat=True"
}

lr_last_peak() {
  python3 - <<PY
middle = float("${1:?middle peak}")
alpha = float("${LAST_LR_ALPHA}")
print(middle * alpha)
PY
}

# Reuse iters=200 main-run checkpoints for the baseline lr point.
link_baseline_lr_checkpoints() {
  local middle="$1"
  local models
  models="$(lr_ablation_models "$middle")"
  local src="$ROOT/results/${LR_ABLATION_MODEL}/bit4/models"
  [[ "$middle" == "0.005" ]] || return 0
  [[ -f "$src/mse/config.json" ]] || return 0
  mkdir -p "$models"
  for v in mse abl_tail_a2_mse_last_band_fkl abl_mid_h3_huber loq_huber_last_band; do
    [[ -d "$src/$v" ]] || continue
    [[ -e "$models/$v" ]] && continue
    ln -sfn "$src/$v" "$models/$v"
  done
}

link_baseline_lr_checkpoints_arabic() {
  local middle="$1"
  local models
  models="$(lr_ablation_models_arabic "$middle")"
  local src="$ROOT/results/${LR_ABLATION_MODEL}/bit4/models_calib_arabic"
  [[ "$middle" == "0.005" ]] || return 0
  [[ -f "$src/loq_huber_last_band/config.json" ]] || return 0
  mkdir -p "$models"
  [[ -e "$models/loq_huber_last_band" ]] && return 0
  ln -sfn "$src/loq_huber_last_band" "$models/loq_huber_last_band"
}
