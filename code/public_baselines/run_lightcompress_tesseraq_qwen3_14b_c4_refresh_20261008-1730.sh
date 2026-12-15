#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || "$1" != "0" ]]; then
  echo "usage: $0 0  # this refresh is restricted to physical GPU 0" >&2
  exit 2
fi

GPU_ID=0
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress_20261008
ENV_PYTHON=/tmp/perblock_lightcompress_env_20261008/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
CONFIG="$SCRIPT_DIR/lightcompress_tesseraq_qwen3_14b_w3_official.yml"
TEXT_ONLY_PATCH="$SCRIPT_DIR/lightcompress_text_only_imports.patch"
POSITION_PATCH="$SCRIPT_DIR/patches/lightcompress_tesseraq_qwen3_position_embeddings.patch"
SOURCE_MODEL=/data01/datasets/Qwen3-14B
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
RUN_TAG=tesseraq_qwen3_14b_w3_c4_refresh_20261008_1732_retry1
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_$RUN_TAG"
CHECKPOINT_ROOT="/tmp/perblock_lightcompress_checkpoints/$RUN_TAG"
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"

for required in \
  "$EXTERNAL_ROOT/llmc/__main__.py" \
  "$ENV_PYTHON" \
  "$CONFIG" \
  "$SOURCE_MODEL/model.safetensors.index.json" \
  "$C4_ARROW"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi

if ! grep -Fq 'from llmc.models.qwen3 import Qwen3' "$EXTERNAL_ROOT/llmc/__main__.py"; then
  git -C "$EXTERNAL_ROOT" apply "$TEXT_ONLY_PATCH"
fi
if ! grep -Fq "self.position_embeddings = self.input['kwargs'][0].get(" \
  "$EXTERNAL_ROOT/llmc/compression/quantization/tesseraq.py"; then
  git -C "$EXTERNAL_ROOT" apply "$POSITION_PATCH"
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data01/home/zukang.xu/.cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"

mkdir -p "$RESULT_ROOT"
python "$REPO_ROOT/code/research_propagation/model_identity.py" \
  --model "$SOURCE_MODEL" --model-tag qwen3_14b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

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
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/c4_ppl_full.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "lightcompress_tesseraq_qwen3_14b_w3a16g128_asym_$RUN_TAG" \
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
    "checkpoint_exists_during_evaluation": True,
    "checkpoint_kind": "fake-dequantized Hugging Face checkpoint",
    "model_safetensors_bytes": model_bytes,
    "quantization": "LightCompress TesseraQ W3A16/G128 asymmetric",
    "extra_inference_modules": 0,
    "retained_after_evaluation": False,
    "note": "Temporary checkpoint is deleted after all quality and bitwidth outputs are written.",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

if [[ "$CHECKPOINT_ROOT" != "/tmp/perblock_lightcompress_checkpoints/$RUN_TAG" ]]; then
  echo "refusing to remove unexpected checkpoint path: $CHECKPOINT_ROOT" >&2
  exit 1
fi
rm -rf -- "$CHECKPOINT_ROOT"

echo "completed: $RESULT_ROOT"
