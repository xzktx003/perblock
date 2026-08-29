#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress.c4s6Zb
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$SCRIPT_DIR/lightcompress_tesseraq_qwen3_14b_w3_official.yml"
POSITION_PATCH="$SCRIPT_DIR/patches/lightcompress_tesseraq_qwen3_position_embeddings.patch"
SOURCE_MODEL=/data01/datasets/Qwen3-14B
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_tesseraq_qwen3_14b_w3_official_retry3_20260829"
CHECKPOINT_ROOT=/var/tmp/perblock_lightcompress_checkpoints/tesseraq_qwen3_14b_w3_official_retry3_20260829
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi
for required in "$EXTERNAL_ROOT/llmc/__main__.py" "$ENV_PYTHON" "$CONFIG" "$POSITION_PATCH"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done
if ! grep -q "quant_out = block(x, \*\*block_kwargs)" \
  "$EXTERNAL_ROOT/llmc/compression/quantization/tesseraq.py"; then
  git -C "$EXTERNAL_ROOT" apply "$POSITION_PATCH"
fi

mkdir -p "$RESULT_ROOT"
python "$REPO_ROOT/code/research_propagation/model_identity.py" \
  --model "$SOURCE_MODEL" --model-tag qwen3_14b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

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
  echo "saved fake-quant checkpoint not found: $MODEL_DIR" >&2
  exit 1
fi

export PYTHONPATH="$REPO_ROOT/code"
python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key lightcompress_tesseraq_qwen3_14b_w3a16g128_asym \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 4 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method LightCompress-TesseraQ-W3A16-G128-asymmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT/checkpoint_provenance.json" "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

output, model_dir = map(Path, sys.argv[1:])
model_bytes = sum(path.stat().st_size for path in model_dir.glob("*.safetensors"))
payload = {
    "checkpoint_path": str(model_dir),
    "checkpoint_exists": model_dir.is_dir(),
    "config_exists": (model_dir / "config.json").is_file(),
    "checkpoint_kind": "fake-dequantized Hugging Face checkpoint",
    "model_safetensors_bytes": model_bytes,
    "quantization": "LightCompress TesseraQ W3A16/G128 asymmetric",
    "extra_inference_modules": 0,
    "note": "Retained temporarily for DPRQ composition; the BF16 file size is not a packed deployment size.",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
