#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID [QUANT_BATCH_SIZE]" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
QUANT_BATCH_SIZE=${4:-2}
if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_gptqmodel_full_128x2048_20260826"
MODEL_DIR="$RESULT_ROOT/model"
CALIBRATION="$RESULT_ROOT/pile_128x2048_s42.jsonl"
EXTERNAL_MODEL_DIR=""
if [[ -n "${PERBLOCK_CHECKPOINT_ROOT:-}" ]]; then
  if [[ "$PERBLOCK_CHECKPOINT_ROOT" != /* ]]; then
    echo "PERBLOCK_CHECKPOINT_ROOT must be an absolute path" >&2
    exit 2
  fi
  EXTERNAL_MODEL_DIR="$PERBLOCK_CHECKPOINT_ROOT/${MODEL_TAG}_w3_gptqmodel_full_128x2048_20260826/model"
fi

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "model config not found: $MODEL/config.json" >&2
  exit 1
fi
if [[ -n "$EXTERNAL_MODEL_DIR" && -e "${EXTERNAL_MODEL_DIR%/model}" ]]; then
  echo "refusing to overwrite existing external checkpoint directory: ${EXTERNAL_MODEL_DIR%/model}" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT"
if [[ -n "$EXTERNAL_MODEL_DIR" ]]; then
  mkdir -p "$EXTERNAL_MODEL_DIR"
  ln -s "$EXTERNAL_MODEL_DIR" "$MODEL_DIR"
fi
python "$SCRIPT_DIR/model_identity.py" \
  --model "$MODEL" \
  --model-tag "$MODEL_TAG" \
  --output "$RESULT_ROOT/model_identity.json" \
  --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" "$QUANT_BATCH_SIZE" <<'PY'
import importlib.metadata
import json
import sys
import time
from pathlib import Path

output, model, model_tag, gpu, quant_batch = sys.argv[1:]
payload = {
    "purpose": "paired_full_budget_gptqmodel_v7_w3_baseline",
    "model": model,
    "model_tag": model_tag,
    "format": "symmetric_integer_W3A16_group128",
    "method": {
        "name": "GPTQModel",
        "version": importlib.metadata.version("gptqmodel"),
        "desc_act": True,
        "true_sequential": True,
        "static_groups": True,
    },
    "calibration": {
        "dataset": "NeelNanda/pile-10k",
        "samples": 128,
        "sequence_length": 2048,
        "batch_size": int(quant_batch),
        "seed": 42,
    },
    "evaluation": {
        "ppl_dataset": "wikitext-2-raw-v1:test",
        "ppl_sequence_length": 2048,
        "task_batch_size": 8,
        "loader": "gptqmodel",
        "backend": "torch",
    },
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$RESULT_ROOT/gpu_before.csv"

python "$SCRIPT_DIR/export_autoround_calibration.py" \
  --model "$MODEL" \
  --output "$CALIBRATION" \
  --dataset NeelNanda/pile-10k \
  --seqlen 2048 \
  --nsamples 128 \
  --seed 42 \
  2>&1 | tee "$RESULT_ROOT/calibration.log"

{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_gptqmodel_v7_baseline.py" \
    --model "$MODEL" \
    --calibration "$CALIBRATION" \
    --output-dir "$MODEL_DIR" \
    --bits 3 \
    --group-size 128 \
    --batch-size "$QUANT_BATCH_SIZE" \
    --device cuda:0 \
    --seed 42
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  --loader gptqmodel \
  --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "${MODEL_TAG}_w3_gptqmodel_full" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  --loader gptqmodel \
  --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/run_protocol.json" <<'PY'
import json
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["completed_at_unix"] = time.time()
payload["completed"] = True
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
