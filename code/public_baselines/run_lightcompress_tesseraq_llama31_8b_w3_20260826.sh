#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress_llama_86f564d
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$SCRIPT_DIR/lightcompress_tesseraq_llama31_8b_w3_official.yml"
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_tesseraq_llama31_8b_w3_official_20260826"
CHECKPOINT_ROOT=/var/tmp/perblock_lightcompress_checkpoints/tesseraq_llama31_8b_w3_official_20260826
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi
for required in "$EXTERNAL_ROOT/llmc/__main__.py" "$ENV_PYTHON" "$CONFIG"; do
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
  echo "saved fake-quant checkpoint not found: $MODEL_DIR" >&2
  exit 1
fi

export PYTHONPATH="$REPO_ROOT/code"
python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key lightcompress_tesseraq_llama31_8b_w3a16g128_asym_official \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/checkpoint_provenance.json" "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

output, model_dir = map(Path, sys.argv[1:])
payload = {
    "checkpoint_path": str(model_dir),
    "checkpoint_exists": model_dir.is_dir(),
    "config_exists": (model_dir / "config.json").is_file(),
    "quantization": "LightCompress TesseraQ fake-quant deployment checkpoint",
    "extra_inference_modules": 0,
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
