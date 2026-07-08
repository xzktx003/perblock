#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR=/data01/home/chenzx/project/auto-round/research/research-20260415
PYTHON_BIN=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
TRANSFORMERS_SRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main
TASKS=arc_challenge,hellaswag,piqa,mmlu,winogrande,openbookqa
PID_FILE="$ROOT_DIR/results/qwen35_parallel_pids.txt"

cd "$ROOT_DIR"

calib_names=(gpqa gsm8k humaneval mmlu gsg)
calib_paths=(
  /data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen/gpqa_calib.json
  /data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen/gsm8k_train_calib.json
  /data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen/humaneval_calib.json
  /data01/home/chenzx/project/auto-round/calib_dataset_128samples_512seqlen/mmlu_val_calib.json
  data/gsg_calib_Qwen3.5-9B.json
)
devices=(cuda:1 cuda:0 cuda:2 cuda:3 cuda:5)
logs=(
  results/quant_eval_Qwen3.5-9B.log
  results/quant_eval_Qwen3.5-9B_gsm8k.log
  results/quant_eval_Qwen3.5-9B_humaneval.log
  results/quant_eval_Qwen3.5-9B_mmlu.log
  results/quant_eval_Qwen3.5-9B_gsg.log
)

: > "$PID_FILE"
pids=()

for i in "${!calib_names[@]}"; do
  name="${calib_names[$i]}"
  path="${calib_paths[$i]}"
  device="${devices[$i]}"
  log="${logs[$i]}"

  echo "[launch] $name on $device -> $log"
  "$PYTHON_BIN" scripts/quantize_and_eval.py \
    --model /data01/home/chenzx/model/Qwen3.5-9B \
    --calib-path "$path" \
    --calib-name "$name" \
    --output-dir results \
    --device "$device" \
    --tasks "$TASKS" \
    --eval-bs 32 \
    --scheme W4A16 \
    --iters 200 \
    --seqlen 256 \
    --nsamples 128 \
    --batch-size 1 \
    --transformers-src "$TRANSFORMERS_SRC" \
    --force-llm-mode \
    > "$log" 2>&1 &

  pid=$!
  pids+=("$pid")
  printf '%s\t%s\t%s\n' "$name" "$pid" "$log" >> "$PID_FILE"
done

status=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  name="${calib_names[$i]}"
  if wait "$pid"; then
    echo "[done] $name"
  else
    echo "[fail] $name"
    status=1
  fi
done

if [[ "$status" -eq 0 ]]; then
  "$PYTHON_BIN" scripts/collect_results.py \
    --results-dir results \
    --models Qwen3-8B Qwen3.5-9B \
    --calibs gpqa gsm8k humaneval mmlu gsg \
    --output results/comparison_full.md
  echo "[done] comparison report -> results/comparison_full.md"
else
  echo "[warn] skipping collect_results because at least one run failed"
  exit "$status"
fi