#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
GPU_ID=0
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
MODEL_DIR="$REPO_ROOT/code/research_propagation/results/tfqc_qwen3_4b_gate0a1_retry2_20260918-142400/quarot_model/transformed_model"
RESULT_ROOT="$REPO_ROOT/code/public_baselines/results/tfqc_qwen3_4b_gate0a1_retry2_20260918-142400"
RUN_MANIFEST="$RESULT_ROOT/run_manifest.json"
RESOLVED_CONFIG="$RESULT_ROOT/resolved_config.yml"
OUTPUT="$RESULT_ROOT/tfqc_quarot_export_gate0a1_identity_20260918-142400.json"

if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite an existing timestamped evaluator result." >&2
  exit 1
fi
for required in "$MODEL_DIR/config.json" "$RUN_MANIFEST" "$RESOLVED_CONFIG" "$ENV_PYTHON"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing prerequisite: $required" >&2
    exit 1
  fi
done

GPU_MEMORY_USED=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [[ "$GPU_MEMORY_USED" -gt 1024 ]]; then
  echo "Refusing to start evaluator: physical GPU $GPU_ID already uses $GPU_MEMORY_USED MiB." >&2
  exit 1
fi
GPU_PIDS=$(nvidia-smi --id="$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')
if [[ -n "$GPU_PIDS" ]]; then
  echo "Refusing to start evaluator: physical GPU $GPU_ID has compute process(es): $GPU_PIDS" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$REPO_ROOT/code/public_baselines/results/tfqc_qwen3_4b_gate0a1_retry2_tmp_20260918-142400"

"$ENV_PYTHON" -m research_propagation.evaluate_tfqc_quarot_export \
  --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 \
  --transformed-model "$MODEL_DIR" \
  --run-manifest "$RUN_MANIFEST" \
  --resolved-config "$RESOLVED_CONFIG" \
  --output "$OUTPUT" \
  --physical-gpu "$GPU_ID"
