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
MODEL_PATH=/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct
MODEL_NAME=Meta-Llama-3.1-8B-Instruct
CONFIG="$SCRIPT_DIR/lightcompress_awq_llama31_8b_w3_official_20261001.yml"
STAMP=20261001
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_awq_llama31_8b_w3_official_${STAMP}"
CHECKPOINT_ROOT=/var/tmp/perblock_lightcompress_checkpoints/awq_llama31_8b_w3_official_${STAMP}
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"
C4_ARROW=/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi
for required in "$EXTERNAL_ROOT/llmc/__main__.py" "$ENV_PYTHON" "$CONFIG" "$C4_ARROW"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python "$REPO_ROOT/code/research_propagation/model_identity.py" \
  --model "$MODEL_PATH" --model-tag llama31_8b \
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
  --model-key "lightcompress_awq_llama31_8b_w3a16g128_sym_${STAMP}" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 --dtype bfloat16 --batch-size 8 \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$MODEL_PATH" \
  --method "LightCompress-AWQ-${MODEL_NAME}-W3A16-G128-symmetric" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT/checkpoint_provenance.json" "$MODEL_DIR" "$MODEL_PATH" <<'PY'
import json
import sys
from pathlib import Path

output, model_dir, source_model = map(Path, sys.argv[1:])
payload = {
    "checkpoint_path": str(model_dir),
    "source_model": str(source_model),
    "checkpoint_exists": model_dir.is_dir(),
    "config_exists": (model_dir / "config.json").is_file(),
    "checkpoint_kind": "fake-dequantized Hugging Face checkpoint",
    "quantization": "LightCompress AWQ W3A16/G128 symmetric",
    "extra_inference_modules": 0,
    "note": "The fake-dequantized checkpoint is reloaded with Transformers for quality evaluation; effective bits are audited separately.",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
