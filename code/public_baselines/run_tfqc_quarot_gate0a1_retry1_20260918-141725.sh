#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
GPU_ID=0
EXTERNAL_ROOT=/tmp/perblock_lightcompress_llama_86f564d
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$REPO_ROOT/code/public_baselines/quarot_qwen3_4b_gate0a1_retry1_20260918-141725.yml"
ENTRYPOINT="$REPO_ROOT/code/public_baselines/llmc_qwen3_entrypoint.py"
RESULT_ROOT="$REPO_ROOT/code/public_baselines/results/tfqc_qwen3_4b_gate0a1_retry1_20260918-141725"
CHECKPOINT_ROOT="$REPO_ROOT/code/research_propagation/results/tfqc_qwen3_4b_gate0a1_retry1_20260918-141725/quarot_model"
TMP_ROOT="$REPO_ROOT/code/public_baselines/results/tfqc_qwen3_4b_gate0a1_retry1_tmp_20260918-141725"

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "Refusing to overwrite an existing timestamped experiment artifact." >&2
  exit 1
fi
for required in "$CONFIG" "$ENTRYPOINT" "$EXTERNAL_ROOT/llmc/__main__.py" "$ENV_PYTHON"; do
  if [[ ! -e "$required" ]]; then
    echo "Missing prerequisite: $required" >&2
    exit 1
  fi
done

GPU_MEMORY_USED=$(nvidia-smi --id="$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
if [[ "$GPU_MEMORY_USED" -gt 1024 ]]; then
  echo "Refusing to start: physical GPU $GPU_ID already uses $GPU_MEMORY_USED MiB." >&2
  exit 1
fi
GPU_PIDS=$(nvidia-smi --id="$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits | sed '/^[[:space:]]*$/d')
if [[ -n "$GPU_PIDS" ]]; then
  echo "Refusing to start: physical GPU $GPU_ID has compute process(es): $GPU_PIDS" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMP_ROOT"
export TMPDIR="$TMP_ROOT"

"$ENV_PYTHON" "$REPO_ROOT/code/public_baselines/run_lightcompress_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --config "$CONFIG" \
  --output-dir "$RESULT_ROOT" \
  --checkpoint-dir "$CHECKPOINT_ROOT" \
  --entrypoint-script "$ENTRYPOINT" \
  --expected-commit "$EXPECTED_COMMIT"

PYTHONPATH="$REPO_ROOT/code" "$ENV_PYTHON" \
  -m research_propagation.evaluate_tfqc_quarot_export \
  --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 \
  --transformed-model "$CHECKPOINT_ROOT" \
  --run-manifest "$RESULT_ROOT/run_manifest.json" \
  --resolved-config "$RESULT_ROOT/resolved_config.yml" \
  --output "$RESULT_ROOT/tfqc_quarot_export_gate0a1_retry1_20260918-141725.json" \
  --physical-gpu "$GPU_ID"
