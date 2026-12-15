#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
BASELINE_MODEL="code/research_propagation/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000/baseline_w3/model"
CANDIDATE_MODEL="code/research_propagation/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000/permuted_w3/model"
BASELINE_AUDIT="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000/paired_baseline_bitwidth.json"
CANDIDATE_AUDIT="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000/permuted_candidate_bitwidth.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
RESULT_ROOT="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_full_quality_gate0b4_20260918-174407"
LOG_FILE="$RESULT_ROOT/gate0b4.log"

cd "$ROOT"
if [[ -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing Gate-0B4 result directory.\n' >&2
  exit 1
fi
if [[ ! -f "$C4_ARROW" || ! -f "$BASELINE_MODEL/config.json" || ! -f "$CANDIDATE_MODEL/config.json" ]]; then
  printf 'Required local dataset or checkpoint is missing.\n' >&2
  exit 1
fi
if [[ ! -f "$BASELINE_AUDIT" || ! -f "$CANDIDATE_AUDIT" ]]; then
  printf 'Required matched-bitwidth audits are missing.\n' >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="code"
export TOKENIZERS_PARALLELISM=false

assert_selected_gpu_idle() {
  local memory_used
  local compute_pids
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | tr -d '[:space:]')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )); then
    printf 'Refusing to use physical GPU1: memory_used_mib=%s\n' "$memory_used"
    return 1
  fi
  if [[ -n "$compute_pids" ]]; then
    printf 'Refusing to use physical GPU1: compute_pids=%s\n' "$compute_pids"
    return 1
  fi
}

run_timed() {
  printf '\nStarting at %s: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$*"
  assert_selected_gpu_idle
  /usr/bin/time -f 'elapsed_seconds=%e max_rss_kib=%M' "$@"
  assert_selected_gpu_idle
}

printf 'Gate-0B4 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Evaluation only: frozen same-run AutoRound W3A16/G128 baseline and global-permutation candidate.\n'
printf 'Execution: one physical GPU1 only; baseline then candidate serially; no training, quantization, or seed ablation.\n'
nvidia-smi --query-gpu=index,name,memory.used --format=csv -i 1
assert_selected_gpu_idle

run_timed "$PYTHON" -c 'import datasets, lm_eval, torch, transformers; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print("torch", torch.__version__, "transformers", transformers.__version__, "lm_eval", getattr(lm_eval, "__version__", "version-unset"), "gpu", torch.cuda.get_device_name(0))'
assert_selected_gpu_idle

evaluate_model() {
  local key="$1"
  local model="$2"
  local wiki_output="$RESULT_ROOT/$key"_wikitext2_test_full.json
  local c4_output="$RESULT_ROOT/$key"_c4_validation_128x2048.json
  local six_output="$RESULT_ROOT/$key"_six_tasks_full.json

  run_timed "$PYTHON" code/research_propagation/evaluate_ppl.py \
    --model "$model" \
    --output "$wiki_output" \
    --dataset wikitext2 \
    --split test \
    --seqlen 2048 \
    --dtype bfloat16 \
    --loader transformers \
    --device cuda:0

  run_timed "$PYTHON" code/research_propagation/evaluate_ppl.py \
    --model "$model" \
    --output "$c4_output" \
    --dataset c4 \
    --split validation \
    --c4-arrow "$C4_ARROW" \
    --max-samples 128 \
    --seqlen 2048 \
    --dtype bfloat16 \
    --loader transformers \
    --device cuda:0

  run_timed "$PYTHON" code/research_propagation/evaluate_six_tasks.py \
    --model "$model" \
    --model-key "$key" \
    --output "$six_output" \
    --device cuda:0 \
    --dtype bfloat16 \
    --batch-size 8 \
    --loader transformers
}

evaluate_model "baseline_w3" "$BASELINE_MODEL"
evaluate_model "permuted_w3" "$CANDIDATE_MODEL"

run_timed "$PYTHON" code/research_propagation/evaluate_tfqc_tied_global_perm_full_quality_gate0b4_20260918_174407.py \
  --baseline-wiki "$RESULT_ROOT/baseline_w3_wikitext2_test_full.json" \
  --candidate-wiki "$RESULT_ROOT/permuted_w3_wikitext2_test_full.json" \
  --baseline-c4 "$RESULT_ROOT/baseline_w3_c4_validation_128x2048.json" \
  --candidate-c4 "$RESULT_ROOT/permuted_w3_c4_validation_128x2048.json" \
  --baseline-six "$RESULT_ROOT/baseline_w3_six_tasks_full.json" \
  --candidate-six "$RESULT_ROOT/permuted_w3_six_tasks_full.json" \
  --baseline-audit "$BASELINE_AUDIT" \
  --candidate-audit "$CANDIDATE_AUDIT" \
  --baseline-model "$BASELINE_MODEL" \
  --candidate-model "$CANDIDATE_MODEL" \
  --output "$RESULT_ROOT/tfqc_tied_global_perm_full_quality_gate0b4_20260918-174407.json" \
  --max-bpw-gap 0.05 \
  --max-wiki-ppl-regression-percent 0.5 \
  --max-c4-ppl-regression-percent 0.5 \
  --max-macro-accuracy-drop-points 0.5 \
  --max-task-drop-points 2.0 \
  --c4-segments 128

printf 'Gate-0B4 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
