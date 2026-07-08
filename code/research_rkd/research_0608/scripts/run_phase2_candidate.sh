#!/usr/bin/env bash
# Run one Phase-2 candidate (bold params + cosine LR) on GPU 0.
set -euo pipefail

NAME="${1:?candidate name, e.g. joint_cos_l015}"
GPU="${2:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
QUANT="$ROOT/scripts/quantize_joint_rkl.py"
MODEL=/data01/datasets/Qwen3-8B
OUT="$ROOT/results/qwen3_8b/bit4/models/${NAME}"
LOG="$ROOT/logs/${NAME}_quant.log"
CFG="$ROOT/EXPERIMENT_CONFIG.json"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

read_cfg() {
  "$PY" - "$1" "$CFG" <<'PY'
import json, sys
name, cfg_path = sys.argv[1], sys.argv[2]
cfg = json.load(open(cfg_path))
for c in cfg["phase2_candidates"]:
    if c["name"] == name:
        print(json.dumps(c))
        break
else:
    raise SystemExit(f"unknown candidate: {name}")
PY
}

CAND="$(read_cfg "$NAME")"
OBJECTIVE="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["objective"])')"
LR_ALPHA="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["lr_alpha"])')"
LAMBDA_FWD="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("lambda_fwd_kl", 0))')"
LAMBDA_MSE="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("lambda_mse_rkl", 0.1))')"
TEMP="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["temperature"])')"
ITERS="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("iters", 300))')"
SCHED="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("lr_scheduler", "cosine"))')"
ETA="$(echo "$CAND" | "$PY" -c 'import json,sys; print(json.load(sys.stdin).get("eta_min_ratio", 0.05))')"

if [[ -f "$OUT/config.json" ]]; then
  echo "[skip] $NAME already quantized"
  exit 0
fi

echo "[quant] $NAME objective=$OBJECTIVE lr_alpha=$LR_ALPHA sched=$SCHED lambda_fwd=$LAMBDA_FWD gpu=$GPU"
"$PY" "$QUANT" \
  --model "$MODEL" \
  --output-dir "$OUT" \
  --objective "$OBJECTIVE" \
  --lambda-fwd-kl "$LAMBDA_FWD" \
  --lambda-mse-rkl "$LAMBDA_MSE" \
  --lr-alpha "$LR_ALPHA" \
  --lr-scheduler "$SCHED" \
  --eta-min-ratio "$ETA" \
  --temperature "$TEMP" \
  --iters "$ITERS" \
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --batch-size 8 \
  --device-map 0 --topk 64 --num-positions 32 \
  --trust-remote-code --force-llm-mode \
  2>&1 | tee "$LOG"

echo "[phase1] run: python3 scripts/plot_tune_figures.py --gpu $GPU --force-overlap --include $NAME"
