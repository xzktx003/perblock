#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
MODEL="/data01/datasets/Qwen3-8B"
AUTO_ROUND_COMMIT="09a92c5e6476730163182744aff3da129b9e2773"
GATE0C2_ROOT="code/research_propagation/results/tfqc_qwen3_8b_global_perm_w3_gate0c2_20260918-184451"
GATE0C2_RESULTS="code/public_baselines/results/tfqc_qwen3_8b_global_perm_w3_gate0c2_20260918-184451"
RUN_ID="${TFQC_CONTEXT_RISK_RUN_ID:-gate0d1_20260918-211255}"
RUN_LABEL="${TFQC_CONTEXT_RISK_RUN_LABEL:-Gate-0D1}"
PHYSICAL_GPU="${TFQC_CONTEXT_RISK_PHYSICAL_GPU:-1}"
RUN_ROOT="code/research_propagation/results/tfqc_context_risk_profile_${RUN_ID}"
RESULT_ROOT="code/public_baselines/results/tfqc_context_risk_profile_${RUN_ID}"
ANCHOR_MODEL="$GATE0C2_ROOT/baseline_w3/model"
SCALAR_MODEL="$GATE0C2_ROOT/permuted_w3/model"
CANDIDATE_BF16="$RUN_ROOT/permuted_bf16_model"
CANDIDATE_RUN="$RUN_ROOT/context_profile_w3"
PROFILE_STATS="$RUN_ROOT/profile_stats.npz"
SCREEN="$RESULT_ROOT/${RUN_ID}_bf16_function_screen.json"
SELECTION_MANIFEST="$RESULT_ROOT/${RUN_ID}_selection_manifest.json"
AUDIT_BASELINE="$GATE0C2_RESULTS/paired_baseline_bitwidth.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
LOG_FILE="$RESULT_ROOT/${RUN_ID}.log"

cd "$ROOT"
if [[ -e "$RUN_ROOT" || -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing %s result directory.\n' "$RUN_LABEL" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" || ! -d "$ANCHOR_MODEL" || ! -d "$SCALAR_MODEL" || ! -f "$C4_ARROW" ]]; then
  printf 'Required local model, Gate-0C2 W3 checkpoints, or C4 Arrow file is missing.\n' >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT" "$RESULT_ROOT/tmp" "$RUN_ROOT"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="code"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$ROOT/$RESULT_ROOT/tmp"

assert_selected_gpu_idle() {
  local memory_used
  local compute_pids
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$PHYSICAL_GPU" | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$PHYSICAL_GPU" | tr -d '[:space:]')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )); then
    printf 'Refusing to use physical GPU%s: memory_used_mib=%s\n' "$PHYSICAL_GPU" "$memory_used"
    return 1
  fi
  if [[ -n "$compute_pids" ]]; then
    printf 'Refusing to use physical GPU%s: compute_pids=%s\n' "$PHYSICAL_GPU" "$compute_pids"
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
printf '%s start: %s\n' "$RUN_LABEL" "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Method: context-risk profile grouping; two states (BF16 source and existing W3 anchor), 180 projections, 360 profile views, 32 groups of 128.\n'
printf 'Quantization: same AutoRound MSE W3A16/G128, Pile-10k 128x2048, 200 iterations, batch 8, deterministic seed 42; no seed ablation.\n'
printf 'Execution: physical GPU%s only; profile collection, candidate quantization, and all evaluations are serial.\n' "$PHYSICAL_GPU"
printf 'Baseline W3 checkpoint and complete results are reused from Gate-0C2; no baseline retraining.\n'
assert_selected_gpu_idle

run_timed "$PYTHON" -c 'import auto_round, datasets, gptqmodel, lm_eval, numpy, torch, transformers; assert torch.cuda.is_available() and torch.cuda.device_count() == 1; torch.cuda.init(); torch.cuda.reset_peak_memory_stats(0); print("torch", torch.__version__, "transformers", transformers.__version__, "gpu", torch.cuda.get_device_name(0))'

run_timed "$PYTHON" code/research_propagation/prepare_tfqc_context_risk_profile_gate0d1_20260918_211255.py \
  --model "$MODEL" \
  --w3-anchor "$ANCHOR_MODEL" \
  --output-model-dir "$CANDIDATE_BF16" \
  --profile-stats "$PROFILE_STATS" \
  --screen "$SCREEN" \
  --manifest "$SELECTION_MANIFEST" \
  --physical-gpu "$PHYSICAL_GPU" \
  --group-size 128 \
  --calibration-segments 8 \
  --seqlen 2048

mkdir -p "$CANDIDATE_RUN"

run_timed "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
  --model "$CANDIDATE_BF16" \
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
  --method "AutoRound-MSE-W3G128-context-risk-profile-${RUN_ID}-qwen3-8b" \
  --output "$RESULT_ROOT/${RUN_ID}_candidate_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$CANDIDATE_RUN/model"

run_timed "$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$CANDIDATE_RUN/model" \
  --output "$RESULT_ROOT/${RUN_ID}_candidate_w3_wikitext2_test_full.json" \
  --dataset wikitext2 \
  --split test \
  --seqlen 2048 \
  --dtype bfloat16 \
  --loader transformers \
  --device cuda:0

run_timed "$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$CANDIDATE_RUN/model" \
  --output "$RESULT_ROOT/${RUN_ID}_candidate_w3_c4_validation_128x2048.json" \
  --dataset c4 \
  --split validation \
  --c4-arrow "$C4_ARROW" \
  --max-samples 128 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --loader transformers \
  --device cuda:0

run_timed "$PYTHON" code/research_propagation/evaluate_six_tasks.py \
  --model "$CANDIDATE_RUN/model" \
  --model-key "context_risk_profile_${RUN_ID}" \
  --output "$RESULT_ROOT/${RUN_ID}_candidate_w3_six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  --loader transformers

run_timed "$PYTHON" code/research_propagation/evaluate_tfqc_tied_global_perm_full_quality_gate0b4_20260918_174407.py \
  --baseline-wiki "$GATE0C2_RESULTS/baseline_w3_wikitext2_test_full.json" \
  --candidate-wiki "$RESULT_ROOT/${RUN_ID}_candidate_w3_wikitext2_test_full.json" \
  --baseline-c4 "$GATE0C2_RESULTS/baseline_w3_c4_validation_128x2048.json" \
  --candidate-c4 "$RESULT_ROOT/${RUN_ID}_candidate_w3_c4_validation_128x2048.json" \
  --baseline-six "$GATE0C2_RESULTS/baseline_w3_six_tasks_full.json" \
  --candidate-six "$RESULT_ROOT/${RUN_ID}_candidate_w3_six_tasks_full.json" \
  --baseline-audit "$AUDIT_BASELINE" \
  --candidate-audit "$RESULT_ROOT/${RUN_ID}_candidate_bitwidth.json" \
  --baseline-model "$ANCHOR_MODEL" \
  --candidate-model "$CANDIDATE_RUN/model" \
  --output "$RESULT_ROOT/${RUN_ID}_full_quality_vs_anchor.json" \
  --baseline-physical-gpu 1 \
  --candidate-physical-gpu "$PHYSICAL_GPU" \
  --max-bpw-gap 0.05 \
  --max-wiki-ppl-regression-percent 0.5 \
  --max-c4-ppl-regression-percent 0.5 \
  --max-macro-accuracy-drop-points 0.5 \
  --max-task-drop-points 2.0 \
  --c4-segments 128

run_timed "$PYTHON" code/research_propagation/evaluate_tfqc_context_risk_profile_gate0d1_20260918_211255.py \
  --full-quality-gate "$RESULT_ROOT/${RUN_ID}_full_quality_vs_anchor.json" \
  --candidate-wiki "$RESULT_ROOT/${RUN_ID}_candidate_w3_wikitext2_test_full.json" \
  --candidate-c4 "$RESULT_ROOT/${RUN_ID}_candidate_w3_c4_validation_128x2048.json" \
  --candidate-six "$RESULT_ROOT/${RUN_ID}_candidate_w3_six_tasks_full.json" \
  --scalar-wiki "$GATE0C2_RESULTS/permuted_w3_wikitext2_test_full.json" \
  --scalar-c4 "$GATE0C2_RESULTS/permuted_w3_c4_validation_128x2048.json" \
  --scalar-six "$GATE0C2_RESULTS/permuted_w3_six_tasks_full.json" \
  --selection-manifest "$SELECTION_MANIFEST" \
  --expected-physical-gpu "$PHYSICAL_GPU" \
  --output "$RESULT_ROOT/${RUN_ID}_result.json"

printf '%s completed: %s\n' "$RUN_LABEL" "$(date '+%Y-%m-%d %H:%M:%S %Z')"
