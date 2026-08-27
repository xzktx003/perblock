#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID [BATCH_SIZE] [LOW_GPU_MEM:0|1]" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
BATCH_SIZE=${4:-8}
LOW_GPU_MEM=${5:-0}

if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi
if [[ "$LOW_GPU_MEM" != 0 && "$LOW_GPU_MEM" != 1 ]]; then
  echo "LOW_GPU_MEM must be 0 or 1" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_qdq_full_128x2048_i200_20260825"
MODEL_DIR="$RESULT_ROOT/model"
EXTERNAL_MODEL_DIR=""
if [[ -n "${PERBLOCK_CHECKPOINT_ROOT:-}" ]]; then
  if [[ "$PERBLOCK_CHECKPOINT_ROOT" != /* ]]; then
    echo "PERBLOCK_CHECKPOINT_ROOT must be an absolute path" >&2
    exit 2
  fi
  EXTERNAL_MODEL_DIR="$PERBLOCK_CHECKPOINT_ROOT/${MODEL_TAG}_w3_qdq_full_128x2048_i200_20260825/model"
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

LOW_GPU_ARGS=()
if [[ "$LOW_GPU_MEM" == 1 ]]; then
  LOW_GPU_ARGS+=(--low-gpu-mem-usage)
fi

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" \
  "$BATCH_SIZE" "$LOW_GPU_MEM" "$REPO_ROOT" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

output, model, model_tag, gpu, batch, low_gpu, repo_root = sys.argv[1:]
payload = {
    "purpose": "cross_scale_full_budget_qdq_behavior_candidate",
    "model": model,
    "model_tag": model_tag,
    "format": "symmetric_integer_W3A16_group128",
    "method": {
        "objective": "middle_huber_terminal_band_rkl_fkl",
        "initializer": "activation_imatrix_scale_search",
        "deployment_constraint": "anchor_error_normalized_post_qdq_displacement",
        "qdq_budget": 0.10,
        "trainable_scope": "rounding_clipping_scale_only",
    },
    "calibration": {
        "dataset": "NeelNanda/pile-10k",
        "samples": 128,
        "sequence_length": 2048,
        "iterations": 200,
        "batch_size": int(batch),
        "seed": 42,
    },
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "low_gpu_mem_usage": bool(int(low_gpu)),
    "auto_round_commit": subprocess.check_output(
        ["git", "-C", str(Path(repo_root) / "code" / "auto_round"), "rev-parse", "HEAD"],
        text=True,
    ).strip(),
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$RESULT_ROOT/gpu_before.csv"

{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_consumer_projected.py" \
    --model "$MODEL" \
    --output-dir "$MODEL_DIR" \
    --mode loq \
    --dataset NeelNanda/pile-10k \
    --bits 3 \
    --group-size 128 \
    --seqlen 2048 \
    --nsamples 128 \
    --iters 200 \
    --batch-size "$BATCH_SIZE" \
    --device-map 0 \
    --seed 42 \
    --force-llm-mode \
    --deterministic \
    --enable-alg-ext \
    --qdq-displacement-budget 0.10 \
    --qdq-metric weight \
    --qdq-samples-per-layer 4096 \
    --qdq-grid-steps 16 \
    "${LOW_GPU_ARGS[@]}"
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "${MODEL_TAG}_w3_qdq_full" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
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
