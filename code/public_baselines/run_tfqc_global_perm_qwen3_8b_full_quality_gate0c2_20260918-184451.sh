#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
MODEL="/data01/datasets/Qwen3-8B"
AUTO_ROUND_COMMIT="09a92c5e6476730163182744aff3da129b9e2773"
RUN_ROOT="code/research_propagation/results/tfqc_qwen3_8b_global_perm_w3_gate0c2_20260918-184451"
PERMUTED_BF16="$RUN_ROOT/permuted_bf16_model"
BASELINE_RUN="$RUN_ROOT/baseline_w3"
CANDIDATE_RUN="$RUN_ROOT/permuted_w3"
RESULT_ROOT="code/public_baselines/results/tfqc_qwen3_8b_global_perm_w3_gate0c2_20260918-184451"
LOG_FILE="$RESULT_ROOT/gate0c2.log"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

cd "$ROOT"
if [[ -e "$RUN_ROOT" || -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing Gate-0C2 result directory.\n' >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" || ! -f "$C4_ARROW" ]]; then
  printf 'Required local Qwen3-8B checkpoint or C4 Arrow file is missing.\n' >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT" "$RESULT_ROOT/tmp"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="code"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$ROOT/$RESULT_ROOT/tmp"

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

actual_commit="$(git -C code/auto_round rev-parse HEAD)"
if [[ "$actual_commit" != "$AUTO_ROUND_COMMIT" ]]; then
  printf 'AutoRound commit mismatch: expected=%s actual=%s\n' "$AUTO_ROUND_COMMIT" "$actual_commit"
  exit 1
fi
printf 'Gate-0C2 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Amendment: Gate-0C1 fixed-prompt max logit error was 0.515625; this gate records diagnostics and requires BF16 WikiText validation PPL delta <=0.1%% before quantization.\n'
printf 'Model: untied Qwen3-8B; hidden size 4096; 36 layers; group size 128.\n'
printf 'W3 config: AutoRound commit %s; symmetric MSE W3A16/G128; Pile-10k 128x2048, 200 iters, batch 8, seed 42.\n' "$actual_commit"
printf 'Execution: physical GPU1 only; BF16 screen, baseline, candidate, then full evaluation serially.\n'
nvidia-smi --query-gpu=index,name,memory.used --format=csv -i 1
assert_selected_gpu_idle

run_timed "$PYTHON" -c 'import auto_round, datasets, lm_eval, torch, transformers; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; print("torch", torch.__version__, "transformers", transformers.__version__, "gpu", torch.cuda.get_device_name(0))'
assert_selected_gpu_idle

run_timed "$PYTHON" code/research_propagation/prepare_tfqc_global_perm_qwen3_8b_gate0c2_20260918_184451.py \
  --model "$MODEL" \
  --output-model-dir "$PERMUTED_BF16" \
  --manifest "$RESULT_ROOT/permuted_export_manifest.json" \
  --physical-gpu 1 \
  --group-size 128

mkdir -p "$BASELINE_RUN" "$CANDIDATE_RUN"

run_timed "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
  --model "$MODEL" \
  --output-dir "$BASELINE_RUN/model" \
  --mode mse \
  --dataset NeelNanda/pile-10k \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --seed 42 \
  --force-llm-mode \
  --deterministic \
  --export-format auto_gptq

run_timed "$PYTHON" code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$MODEL" \
  --method AutoRound-MSE-W3G128-same-run-unpermuted-qwen3-8b \
  --output "$RESULT_ROOT/paired_baseline_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$BASELINE_RUN/model"

run_timed "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
  --model "$PERMUTED_BF16" \
  --output-dir "$CANDIDATE_RUN/model" \
  --mode mse \
  --dataset NeelNanda/pile-10k \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --seed 42 \
  --force-llm-mode \
  --deterministic \
  --export-format auto_gptq

run_timed "$PYTHON" code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$MODEL" \
  --method AutoRound-MSE-W3G128-global-residual-permutation-qwen3-8b \
  --output "$RESULT_ROOT/permuted_candidate_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$CANDIDATE_RUN/model"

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

evaluate_model "baseline_w3" "$BASELINE_RUN/model"
evaluate_model "permuted_w3" "$CANDIDATE_RUN/model"

run_timed "$PYTHON" code/research_propagation/evaluate_tfqc_tied_global_perm_full_quality_gate0b4_20260918_174407.py \
  --baseline-wiki "$RESULT_ROOT/baseline_w3_wikitext2_test_full.json" \
  --candidate-wiki "$RESULT_ROOT/permuted_w3_wikitext2_test_full.json" \
  --baseline-c4 "$RESULT_ROOT/baseline_w3_c4_validation_128x2048.json" \
  --candidate-c4 "$RESULT_ROOT/permuted_w3_c4_validation_128x2048.json" \
  --baseline-six "$RESULT_ROOT/baseline_w3_six_tasks_full.json" \
  --candidate-six "$RESULT_ROOT/permuted_w3_six_tasks_full.json" \
  --baseline-audit "$RESULT_ROOT/paired_baseline_bitwidth.json" \
  --candidate-audit "$RESULT_ROOT/permuted_candidate_bitwidth.json" \
  --baseline-model "$BASELINE_RUN/model" \
  --candidate-model "$CANDIDATE_RUN/model" \
  --output "$RESULT_ROOT/shared_full_quality_checks.json" \
  --max-bpw-gap 0.05 \
  --max-wiki-ppl-regression-percent 0.5 \
  --max-c4-ppl-regression-percent 0.5 \
  --max-macro-accuracy-drop-points 0.5 \
  --max-task-drop-points 2.0 \
  --c4-segments 128

run_timed "$PYTHON" code/research_propagation/evaluate_tfqc_global_perm_qwen3_8b_gain_gate0c1_20260918_183526.py \
  --base-gate "$RESULT_ROOT/shared_full_quality_checks.json" \
  --output "$RESULT_ROOT/tfqc_global_perm_qwen3_8b_full_quality_gate0c2_20260918-184451.json" \
  --min-mean-improvement-percent 0.1

printf 'Gate-0C2 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
