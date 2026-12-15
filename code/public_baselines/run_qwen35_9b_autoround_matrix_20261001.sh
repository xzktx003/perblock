#!/usr/bin/env bash
set -euo pipefail

# One-method-at-a-time Qwen3.5-9B W3A16 evaluation.  The script deliberately
# keeps the checkpoint until WikiText-2, C4 and all six lm_eval tasks finish;
# callers may move the result directory to /tmp afterwards to reclaim space.
if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "usage: $0 METHOD(rtN|autoround|fp16) PHYSICAL_GPU_ID RUN_STAMP [ITERS] [BATCH_SIZE]" >&2
  exit 2
fi

METHOD=$1
GPU_ID=$2
RUN_STAMP=$3
ITERS=${4:-200}
BATCH_SIZE=${5:-16}
MODEL=/data01/datasets/Qwen3.5-9B
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RESULT_ROOT="$ROOT_DIR/code/public_baselines/results/qwen35_9b_${METHOD}_w3g128_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"
RAW_MODEL_DIR="$RESULT_ROOT/model_raw"
C4_ARROW=/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
if [[ "$METHOD" != fp16 && "$METHOD" != rtn && "$METHOD" != autoround ]]; then
  echo "METHOD must be fp16, rtn, or autoround" >&2
  exit 2
fi
mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$ROOT_DIR/code"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1

STARTED=$(date +%s)
python "$ROOT_DIR/code/research_propagation/model_identity.py" \
  --model "$MODEL" --model-tag qwen35_9b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

if [[ "$METHOD" != fp16 ]]; then
  EXTRA=()
  if [[ "$METHOD" == rtn ]]; then
    QUANT_ITERS=0
    EXTRA+=(--disable-opt-rtn)
  else
    QUANT_ITERS="$ITERS"
  fi
  mkdir -p "$RESULT_ROOT/tmp" "$RESULT_ROOT/accelerate_offload"
  export TMPDIR="$RESULT_ROOT/tmp"
  export AR_WORK_SPACE="$RESULT_ROOT/accelerate_offload"
  /usr/bin/time -v python "$ROOT_DIR/code/research_propagation/quantize_autoround_reference.py" \
    --model "$MODEL" --output-dir "$RAW_MODEL_DIR" --device-map 0 \
    --bits 3 --group-size 128 --dataset NeelNanda/pile-10k \
    --seqlen 2048 --nsamples 128 --iters "$QUANT_ITERS" \
    --batch-size "$BATCH_SIZE" --seed 42 --low-gpu-mem-usage \
    --format auto_round --trust-remote-code --force-llm-mode "${EXTRA[@]}" \
    2>&1 | tee "$RESULT_ROOT/quantize.log"
  PYTHONPATH="$ROOT_DIR/code" python "$ROOT_DIR/code/public_baselines/clean_autoround_qwen35_checkpoint.py" \
    --source "$RAW_MODEL_DIR" --output "$MODEL_DIR" \
    2>&1 | tee "$RESULT_ROOT/clean_export.log"
  RAW_ARCHIVE="/tmp/perblock_qwen35_${METHOD}_${RUN_STAMP}_raw"
  if [[ -e "$RAW_ARCHIVE" ]]; then
    echo "refusing to overwrite raw archive: $RAW_ARCHIVE" >&2
    exit 1
  fi
  mv "$RAW_MODEL_DIR" "$RAW_ARCHIVE"
  python - "$RESULT_ROOT/raw_checkpoint_archive.json" "$RAW_ARCHIVE" <<'PY'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"moved_to": sys.argv[2], "recoverable": True}, indent=2) + "\n")
PY
else
  MODEL_DIR="$MODEL"
fi

python "$ROOT_DIR/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  --trust-remote-code 2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

python "$ROOT_DIR/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

if [[ "$METHOD" != fp16 ]]; then
  python "$ROOT_DIR/code/public_baselines/audit_effective_bitwidth.py" \
    --reference-model "$MODEL" \
    --method "AutoRound-${METHOD}-W3A16-G128-symmetric" \
    --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
    --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
    2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"
fi

python "$ROOT_DIR/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key "qwen35_9b_${METHOD}_w3g128_${RUN_STAMP}" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size "$BATCH_SIZE" --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT" "$STARTED" "$METHOD" "$MODEL_DIR" <<'PY'
import json
import sys
import time
from pathlib import Path

root = Path(sys.argv[1])
payload = {
    "model": "/data01/datasets/Qwen3.5-9B",
    "method": sys.argv[3],
    "checkpoint": sys.argv[4],
    "protocol": {
        "weight_quantization": "W3A16 symmetric group-size 128",
        "calibration": "NeelNanda/pile-10k, 128 samples x 2048 tokens"
        if sys.argv[3] != "fp16"
        else None,
        "ppl": ["WikiText-2 test", "C4 validation 128 samples"],
        "accuracy": ["ARC-C", "ARC-E", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande"],
        "single_physical_gpu": True,
    },
    "completed": True,
    "elapsed_seconds": time.time() - int(sys.argv[2]),
}
(root / "run_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

if [[ -d "$RESULT_ROOT/tmp" ]]; then rm -rf "$RESULT_ROOT/tmp"; fi
if [[ -d "$RESULT_ROOT/accelerate_offload" ]]; then rm -rf "$RESULT_ROOT/accelerate_offload"; fi
echo "completed: $RESULT_ROOT"
