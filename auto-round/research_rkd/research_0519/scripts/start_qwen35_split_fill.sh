#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/chenzx/project/auto-round/research_rkd/research_0519
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
EVAL=/data01/home/chenzx/project/auto-round/research_rkd/research_0518/scripts/evaluate_full_tasks.py
TRANSFORMERS_SRC=/data01/home/chenzx/project/auto-round/research/research-20260403/third_party/transformers_main
TASKS="mmlu,truthfulqa_mc2,arc_challenge,gsm8k,bbh,agieval"

launch_fill_job() {
  local gpu_id="$1"
  local out_file="$2"
  local model_spec="$3"
  local log_file="$4"

  setsid nohup env \
    CUDA_VISIBLE_DEVICES="$gpu_id" \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_ALLOW_CODE_EVAL=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false \
    "$PY" "$EVAL" \
    --out-file "$out_file" \
    --reuse-fp-results-file "$ROOT/results/qwen35_9b/fp_eval.json" \
    --reuse-results-file "$ROOT/results/qwen35_9b/bit4/eval.json" \
    --tasks "$TASKS" \
    --device cuda:0 \
    --dtype bfloat16 \
    --batch-size 4 \
    --max-batch-size 4 \
    --task-by-task \
    --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC" \
    --model-spec "$model_spec" \
    > "$log_file" 2>&1 < /dev/null &

  echo $!
}

wait_and_merge() {
  local mse_pid="$1"
  local overlap_pid="$2"
  local log_file="$3"

  setsid nohup bash "$0" --merge "$mse_pid" "$overlap_pid" "$TASKS" > "$log_file" 2>&1 < /dev/null &
  echo $!
}

run_merge_mode() {
  local mse_pid="$1"
  local overlap_pid="$2"
  local tasks="$3"

  while kill -0 "$mse_pid" 2>/dev/null || kill -0 "$overlap_pid" 2>/dev/null; do
    echo "$(date -Is) waiting for fill jobs: mse_pid=$mse_pid overlap_pid=$overlap_pid"
    sleep 60
  done

  "$PY" "$EVAL" \
    --out-file "$ROOT/results/qwen35_9b/bit4/eval.json" \
    --reuse-fp-results-file "$ROOT/results/qwen35_9b/fp_eval.json" \
    --reuse-results-file "$ROOT/results/qwen35_9b/bit4/fill_gpu0_mse.json" \
    --reuse-results-file "$ROOT/results/qwen35_9b/bit4/fill_gpu7_overlap_peak.json" \
    --tasks "$tasks" \
    --device cuda:0 \
    --dtype bfloat16 \
    --batch-size 4 \
    --max-batch-size 4 \
    --task-by-task \
    --trust-remote-code \
    --transformers-src "$TRANSFORMERS_SRC"

  "$PY" "$ROOT/scripts/build_report.py"
  echo "$(date -Is) qwen35 split fill merge completed"
}

if [[ "${1:-}" == "--merge" ]]; then
  run_merge_mode "$2" "$3" "$4"
  exit 0
fi

mkdir -p "$ROOT/logs"

MSE_LOG="$ROOT/logs/qwen35_9b_gpu0_fill_mse_$(date +%Y%m%d_%H%M%S).log"
OVERLAP_LOG="$ROOT/logs/qwen35_9b_gpu7_fill_overlap_$(date +%Y%m%d_%H%M%S).log"
MERGE_LOG="$ROOT/logs/qwen35_9b_fill_merge_$(date +%Y%m%d_%H%M%S).log"

MSE_PID=$(launch_fill_job \
  0 \
  "$ROOT/results/qwen35_9b/bit4/fill_gpu0_mse.json" \
  "w4_mse=$ROOT/results/qwen35_9b/bit4/models/mse" \
  "$MSE_LOG")

OVERLAP_PID=$(launch_fill_job \
  7 \
  "$ROOT/results/qwen35_9b/bit4/fill_gpu7_overlap_peak.json" \
  "w4_overlap_peak=$ROOT/results/qwen35_9b/bit4/models/weighted_overlap_head_focus_abnormal_peak" \
  "$OVERLAP_LOG")

MERGE_PID=$(wait_and_merge "$MSE_PID" "$OVERLAP_PID" "$MERGE_LOG")

echo "mse_pid=$MSE_PID log=$MSE_LOG"
echo "overlap_pid=$OVERLAP_PID log=$OVERLAP_LOG"
echo "merge_pid=$MERGE_PID log=$MERGE_LOG"