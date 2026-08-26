#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress_llama_86f564d
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$SCRIPT_DIR/lightcompress_quarot_tesseraq_llama31_8b_w3.yml"
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_quarot_tesseraq_llama31_8b_w3_20260826"
CHECKPOINT_ROOT=/var/tmp/perblock_lightcompress_checkpoints/quarot_tesseraq_llama31_8b_w3_20260826
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"
QUAROT_MODEL=/var/tmp/perblock_lightcompress_checkpoints/quarot_llama31_8b_w3_stage1_retry1_20260826/transformed_model

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi
for required in \
  "$EXTERNAL_ROOT/llmc/__main__.py" \
  "$ENV_PYTHON" \
  "$CONFIG" \
  "$QUAROT_MODEL/config.json"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false

"$ENV_PYTHON" "$SCRIPT_DIR/run_lightcompress_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --config "$CONFIG" \
  --output-dir "$RESULT_ROOT" \
  --checkpoint-dir "$CHECKPOINT_ROOT" \
  --expected-commit "$EXPECTED_COMMIT" \
  2>&1 | tee "$RESULT_ROOT/runner.log"

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "saved QuaRot-TesseraQ checkpoint not found: $MODEL_DIR" >&2
  exit 1
fi

python - "$RESULT_ROOT/checkpoint_provenance.json" "$MODEL_DIR" "$QUAROT_MODEL" <<'PY'
import json
import sys
from pathlib import Path

output, model_dir, quarot_model = map(Path, sys.argv[1:])
payload = {
    "checkpoint_path": str(model_dir),
    "checkpoint_exists": model_dir.is_dir(),
    "config_exists": (model_dir / "config.json").is_file(),
    "quarot_input_path": str(quarot_model),
    "quarot_input_exists": quarot_model.is_dir(),
    "pipeline": "QuaRot BF16 transform -> TesseraQ scale/clipping/rounding training",
    "quantization": "asymmetric W3A16 group-128 fake-quant checkpoint",
    "online_hadamard_required_at_inference": True,
    "effective_average_bits_per_logical_parameter": 4.830352084,
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
