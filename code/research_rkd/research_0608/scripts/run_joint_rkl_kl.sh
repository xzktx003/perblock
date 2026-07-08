#!/usr/bin/env bash
# Band-RKL + forward-KL joint loss experiment.
set -euo pipefail

GPU="${1:-0}"
LAMBDA_FWD="${2:-0.05}"
NAME="band_rkl_kl_a${LAMBDA_FWD//./}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
QUANT="$ROOT/scripts/quantize_joint_rkl.py"
MODEL=/data01/datasets/Qwen3-8B
OUT="$ROOT/results/qwen3_8b/bit4/models/${NAME}"
LOG="$ROOT/logs/qwen3_8b_${NAME}_quant.log"

mkdir -p "$ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"

if [[ -f "$OUT/config.json" ]]; then
  echo "[skip] $NAME exists"
else
  echo "[quant] $NAME lambda_fwd_kl=$LAMBDA_FWD gpu=$GPU"
  "$PY" "$QUANT" \
    --model "$MODEL" \
    --output-dir "$OUT" \
    --objective band_rkl_kl_joint_lr025 \
    --lambda-fwd-kl "$LAMBDA_FWD" \
    --temperature 0.65 \
    --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters 200 \
    --batch-size 8 --device-map 0 --topk 64 --num-positions 32 \
    --trust-remote-code --force-llm-mode \
    2>&1 | tee "$LOG"
fi

# Early screen (reuse early eval script with symlink name mapping)
EVAL_NAME="${NAME}"
bash "$ROOT/scripts/run_early_eval_joint.sh" "$EVAL_NAME" "$GPU" "$LAMBDA_FWD"
