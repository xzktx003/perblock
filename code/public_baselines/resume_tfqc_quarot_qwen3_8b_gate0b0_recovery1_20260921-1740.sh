#!/usr/bin/env bash
set -euo pipefail

ROOT=/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
GPU_ID=0
PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
RUN_ROOT="$ROOT/code/research_propagation/results/tfqc_qwen3_8b_quarot_w3_gate0b0_20260921-1720"
RESULT_ROOT="$ROOT/code/public_baselines/results/tfqc_qwen3_8b_quarot_w3_gate0b0_recovery1_20260921-1740"
QUAROT_MODEL="$RUN_ROOT/quarot_model/transformed_model"
COMPAT_MODEL="$RUN_ROOT/quarot_model/tokenizer_compat_view"
MODEL_DIR="$RUN_ROOT/model_recovery1"
ANCHOR="$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"

for path in "$RESULT_ROOT" "$MODEL_DIR"; do
  if [[ -e "$path" ]]; then
    echo "Refusing to overwrite timestamped recovery artifact: $path" >&2
    exit 1
  fi
done
for required in "$QUAROT_MODEL/config.json" "$QUAROT_MODEL/model.safetensors" \
  "$COMPAT_MODEL/tokenizer_view_manifest.json" \
  "$ROOT/code/public_baselines/quarot_qwen3_8b_gate0a_20260921-1720.yml" \
  "$ROOT/code/public_baselines/results/tfqc_qwen3_8b_quarot_w3_gate0b0_20260921-1720/original_bf16_wikitext2_validation.json" \
  "$ANCHOR/config.json" \
  "$ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/effective_bitwidth.json"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing recovery prerequisite: $required" >&2
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/code"
mkdir -p "$RESULT_ROOT" "$RESULT_ROOT/tmp"
export TMPDIR="$RESULT_ROOT/tmp"
exec >"$RESULT_ROOT/recovery1.log" 2>&1

assert_gpu_idle() {
  local memory_used compute_pids
  memory_used="$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --id="$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )) || [[ -n "$compute_pids" ]]; then
    echo "Refusing/aborting: GPU $GPU_ID is not exclusively idle (memory=${memory_used}MiB pids=${compute_pids:-none})." >&2
    return 1
  fi
}

echo "Recovery-1 start: $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "No QuaRot rerun; no optimizer or threshold changes; source tokenizer files are linked into a fresh read-only view."
assert_gpu_idle
"$PYTHON" - "$COMPAT_MODEL/tokenizer_view_manifest.json" "$COMPAT_MODEL" "$QUAROT_MODEL" <<'PY'
import json
import os
import sys
from pathlib import Path

manifest_path, compat_dir, quarot_dir = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
if manifest.get("quarot_model") != str(quarot_dir.resolve()):
    raise RuntimeError("compatibility view points to a different QuaRot checkpoint")
if manifest.get("output_dir") != str(compat_dir.resolve()):
    raise RuntimeError("compatibility view manifest path mismatch")
if not manifest.get("token_checks") or not all(
    os.path.samefile(compat_dir / name, target)
    for name, target in manifest["linked_model_files"].items()
):
    raise RuntimeError("transformed model links or token-ID checks are incomplete")
if not all(
    os.path.samefile(compat_dir / name, target)
    for name, target in manifest["linked_tokenizer_files"].items()
):
    raise RuntimeError("source tokenizer links changed after preflight")
print("compatibility_view_preflight=passed")
PY

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$COMPAT_MODEL" \
  --output "$RESULT_ROOT/quarot_bf16_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

"$PYTHON" "$ROOT/code/research_propagation/evaluate_tfqc_quarot_ppl_gate0a2.py" \
  --reference-result "$ROOT/code/public_baselines/results/tfqc_qwen3_8b_quarot_w3_gate0b0_20260921-1720/original_bf16_wikitext2_validation.json" \
  --candidate-result "$RESULT_ROOT/quarot_bf16_wikitext2_validation.json" \
  --output "$RESULT_ROOT/quarot_bf16_ppl_gate0a2.json" \
  --physical-gpu "$GPU_ID" --max-ppl-increase-percent 1.0

assert_gpu_idle
"$PYTHON" "$ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$ANCHOR" \
  --output "$RESULT_ROOT/autoround_anchor_w3_wikitext2_validation.json" \
  --dataset wikitext2 --split validation --max-samples 8 --seqlen 2048 \
  --dtype bfloat16 --device cuda:0

assert_gpu_idle
/usr/bin/time -v "$PYTHON" "$ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$COMPAT_MODEL" \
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
  --anchor-model "$ANCHOR" --candidate-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/quarot_w3_matched_gate0b0.json" \
  --physical-gpu "$GPU_ID" --max-relative-ppl-increase-percent 1.0 --max-bpw-gap 0.05

echo "Recovery-1 completed: $(date '+%Y-%m-%d %H:%M:%S %Z')"
