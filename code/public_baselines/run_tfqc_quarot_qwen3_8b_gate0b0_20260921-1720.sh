#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
GPU_ID=0
EXTERNAL_ROOT=/tmp/perblock_lightcompress_llama_86f564d
PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$ROOT/code/public_baselines/quarot_qwen3_8b_gate0a_20260921-1720.yml"
ENTRYPOINT="$ROOT/code/public_baselines/llmc_qwen3_entrypoint.py"
RUN_ROOT="$ROOT/code/research_propagation/results/tfqc_qwen3_8b_quarot_w3_gate0b0_20260921-1720"
RESULT_ROOT="$ROOT/code/public_baselines/results/tfqc_qwen3_8b_quarot_w3_gate0b0_20260921-1720"
QUAROT_MODEL="$RUN_ROOT/quarot_model"
MODEL_DIR="$RUN_ROOT/model"
TMP_ROOT="$RESULT_ROOT/tmp"

for path in "$RUN_ROOT" "$RESULT_ROOT"; do
  if [[ -e "$path" ]]; then
    echo "Refusing to overwrite timestamped experiment artifact: $path" >&2
    exit 1
  fi
done
for required in "$CONFIG" "$ENTRYPOINT" "$EXTERNAL_ROOT/llmc/__main__.py" "$PYTHON" \
  "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model/config.json" \
  "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/effective_bitwidth.json"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing prerequisite: $required" >&2
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/code"
mkdir -p "$RUN_ROOT" "$RESULT_ROOT" "$TMP_ROOT"
export TMPDIR="$TMP_ROOT"
exec >"$RUN_ROOT/gate0b0.log" 2>&1

assert_gpu_idle() {
  local memory_used compute_pids
  memory_used="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --id="$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )) || [[ -n "$compute_pids" ]]; then
    echo "Refusing/aborting: GPU $GPU_ID is not exclusively idle (memory=${memory_used}MiB pids=${compute_pids:-none})." >&2
    return 1
  fi
}

echo "Gate-0B0 start: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "Purpose: qualify a QuaRot->AutoRound W3/G128 anchor before any RAUBA candidate fine-tuning."
echo "Model: Qwen3-8B; physical GPU $GPU_ID only; no concurrent experiment."
echo "Frozen checks: BF16 QuaRot PPL <= +1%; then W3 effective bpw gap <= 0.05 and W3 PPL <= +1%."
assert_gpu_idle

"$PYTHON" "$ROOT/code/public_baselines/run_lightcompress_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --config "$CONFIG" \
  --output-dir "$RESULT_ROOT/quarot_transform" \
  --checkpoint-dir "$QUAROT_MODEL" \
  --entrypoint-script "$ENTRYPOINT" \
  --expected-commit "$EXPECTED_COMMIT"

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model /data01/datasets/Qwen3-8B \
  --output "$RESULT_ROOT/original_bf16_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$QUAROT_MODEL" \
  --output "$RESULT_ROOT/quarot_bf16_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

"$PYTHON" "$ROOT/code/research_propagation/evaluate_tfqc_quarot_ppl_gate0a2.py" \
  --reference-result "$RESULT_ROOT/original_bf16_wikitext2_validation.json" \
  --candidate-result "$RESULT_ROOT/quarot_bf16_wikitext2_validation.json" \
  --output "$RESULT_ROOT/quarot_bf16_ppl_gate0a2.json" \
  --physical-gpu "$GPU_ID" --max-ppl-increase-percent 1.0

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model" \
  --output "$RESULT_ROOT/autoround_anchor_w3_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

assert_gpu_idle
/usr/bin/time -v "$PYTHON" "$ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$QUAROT_MODEL" \
  --output-dir "$MODEL_DIR" \
  --mode mse --dataset NeelNanda/pile-10k --bits 3 --group-size 128 \
  --seqlen 2048 --nsamples 128 --iters 200 --batch-size 8 \
  --device-map 0 --seed 42 --force-llm-mode --deterministic --export-format auto_gptq

"$PYTHON" "$ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model /data01/datasets/Qwen3-8B \
  --method QuaRot-AutoRound-W3G128 \
  --output "$RESULT_ROOT/quarot_candidate_effective_bitwidth.json" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR"

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/quarot_candidate_w3_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

"$PYTHON" "$ROOT/code/research_propagation/evaluate_tfqc_w3_matched_gate0b0.py" \
  --anchor-ppl "$RESULT_ROOT/autoround_anchor_w3_wikitext2_validation.json" \
  --candidate-ppl "$RESULT_ROOT/quarot_candidate_w3_wikitext2_validation.json" \
  --anchor-audit "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/effective_bitwidth.json" \
  --candidate-audit "$RESULT_ROOT/quarot_candidate_effective_bitwidth.json" \
  --anchor-model "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model" \
  --candidate-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/quarot_w3_matched_gate0b0.json" \
  --physical-gpu "$GPU_ID" --max-relative-ppl-increase-percent 1.0 --max-bpw-gap 0.05

echo "Gate-0B0 completed: $(date '+%Y-%m-%d %H:%M:%S %Z')"
