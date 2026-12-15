#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
MODEL="/data01/datasets/Qwen3-4B-Instruct-2507"
PERM_RESULT="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_gate0b2_20260918-161000/tfqc_tied_global_perm_gate0b2_20260918-161000.json"
RUN_ROOT="code/research_propagation/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000"
BASELINE_RUN="$RUN_ROOT/baseline_w3"
CANDIDATE_RUN="$RUN_ROOT/permuted_w3"
PERMUTED_BF16="$RUN_ROOT/permuted_bf16_model"
RESULT_ROOT="code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_w3_gate0b3_20260918-163000"
EXPORT_MANIFEST="$RESULT_ROOT/permuted_export_manifest.json"
LOG_FILE="$RESULT_ROOT/gate0b3.log"
AUTO_ROUND_COMMIT="09a92c5e6476730163182744aff3da129b9e2773"
HISTORICAL_ANCHOR="code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
HISTORICAL_PPL="code/public_baselines/results/tfqc_qwen3_4b_quarot_w3_gate0b0_20260918-150000/autoround_anchor_wikitext2_validation.json"
HISTORICAL_AUDIT="code/public_baselines/results/qwen3_4b_autoround_w3_bit_audit_20260918-145341.json"

cd "$ROOT"
if [[ -e "$RUN_ROOT" || -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing Gate-0B3 result directory.\n' >&2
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

actual_commit="$(git -C code/auto_round rev-parse HEAD)"
if [[ "$actual_commit" != "$AUTO_ROUND_COMMIT" ]]; then
  printf 'AutoRound commit mismatch: expected=%s actual=%s\n' "$AUTO_ROUND_COMMIT" "$actual_commit"
  exit 1
fi
printf 'Gate-0B3 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Quantizer: AutoRound commit %s, MSE symmetric W3A16/G128, Pile-10k 128x2048, 200 iters, batch 8\n' "$actual_commit"
printf 'Execution: one physical GPU1 only, baseline then permuted candidate serially; no TFQC training\n'
printf 'Quality: paired same-run PPL improvement >=0.1%%, historical-anchor PPL <=+1%%, effective bpw gaps <=0.05\n'
nvidia-smi --query-gpu=index,name,memory.used --format=csv -i 1

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/prepare_tfqc_tied_global_perm_w3_gate0b3_20260918_163000.py \
  --model "$MODEL" \
  --permutation-result "$PERM_RESULT" \
  --output-model-dir "$PERMUTED_BF16" \
  --manifest "$EXPORT_MANIFEST" \
  --physical-gpu 1

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$PERMUTED_BF16" \
  --output "$RESULT_ROOT/permuted_bf16_roundtrip_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

"$PYTHON" code/research_propagation/evaluate_tfqc_tied_global_perm_roundtrip_gate0b3_20260918_163000.py \
  --baseline-ppl code/public_baselines/results/tfqc_qwen3_4b_tied_global_perm_gate0b2_20260918-161000/baseline_wikitext2_validation.json \
  --candidate-ppl "$RESULT_ROOT/permuted_bf16_roundtrip_wikitext2_validation.json" \
  --export-manifest "$EXPORT_MANIFEST" \
  --output "$RESULT_ROOT/tied_permutation_bf16_roundtrip_gate.json" \
  --max-ppl-increase-percent 0.1

mkdir -p "$BASELINE_RUN"
assert_selected_gpu_idle
/usr/bin/time -v "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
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
  --export-format auto_gptq \
  2>&1 | tee "$BASELINE_RUN/quantize.log"

"$PYTHON" code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$MODEL" \
  --method AutoRound-MSE-W3G128-same-run-unpermuted \
  --output "$RESULT_ROOT/paired_baseline_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$BASELINE_RUN/model"

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$BASELINE_RUN/model" \
  --output "$RESULT_ROOT/paired_baseline_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

mkdir -p "$CANDIDATE_RUN"
assert_selected_gpu_idle
/usr/bin/time -v "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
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
  --export-format auto_gptq \
  2>&1 | tee "$CANDIDATE_RUN/quantize.log"

"$PYTHON" code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$MODEL" \
  --method AutoRound-MSE-W3G128-global-tied-permutation \
  --output "$RESULT_ROOT/permuted_candidate_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$CANDIDATE_RUN/model"

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$CANDIDATE_RUN/model" \
  --output "$RESULT_ROOT/permuted_candidate_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

"$PYTHON" code/research_propagation/evaluate_tfqc_tied_global_perm_w3_gate0b3_20260918_163000.py \
  --paired-baseline-ppl "$RESULT_ROOT/paired_baseline_wikitext2_validation.json" \
  --permuted-candidate-ppl "$RESULT_ROOT/permuted_candidate_wikitext2_validation.json" \
  --historical-anchor-ppl "$HISTORICAL_PPL" \
  --paired-baseline-audit "$RESULT_ROOT/paired_baseline_bitwidth.json" \
  --permuted-candidate-audit "$RESULT_ROOT/permuted_candidate_bitwidth.json" \
  --historical-anchor-audit "$HISTORICAL_AUDIT" \
  --paired-baseline-model "$BASELINE_RUN/model" \
  --permuted-candidate-model "$CANDIDATE_RUN/model" \
  --historical-anchor-model "$HISTORICAL_ANCHOR" \
  --export-manifest "$EXPORT_MANIFEST" \
  --roundtrip-gate "$RESULT_ROOT/tied_permutation_bf16_roundtrip_gate.json" \
  --output "$RESULT_ROOT/tfqc_tied_global_perm_w3_gate0b3_20260918-163000.json" \
  --max-candidate-vs-historical-anchor-percent 1.0 \
  --max-bpw-gap 0.05 \
  --min-relative-ppl-improvement-percent 0.1

printf 'Gate-0B3 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
