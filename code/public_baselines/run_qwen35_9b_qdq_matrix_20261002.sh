#!/usr/bin/env bash
set -euo pipefail

# Full QDQ/consumer-constrained run for the Qwen3.5 hybrid text stack.
# Only one visible physical GPU is used; the raw AutoRound overlay is moved
# to /tmp after a cleaned deployable view has been evaluated.
if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID RUN_STAMP [BATCH_SIZE] [ITERS]" >&2
  exit 2
fi

GPU_ID=$1
RUN_STAMP=$2
BATCH_SIZE=${3:-8}
ITERS=${4:-200}
MODEL=/data01/datasets/Qwen3.5-9B
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
RESULT_ROOT="$ROOT_DIR/code/public_baselines/results/qwen35_9b_qdq_w3g128_${RUN_STAMP}"
RAW_MODEL_DIR="$RESULT_ROOT/model_raw"
MODEL_DIR="$RESULT_ROOT/model"
C4_ARROW=/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT" "$RESULT_ROOT/tmp" "$RESULT_ROOT/accelerate_offload"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$ROOT_DIR/code"
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=1
export TMPDIR="$RESULT_ROOT/tmp"
export AR_WORK_SPACE="$RESULT_ROOT/accelerate_offload"

python "$ROOT_DIR/code/research_propagation/model_identity.py" \
  --model "$MODEL" --model-tag qwen35_9b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

STARTED=$(date +%s)
{
  /usr/bin/time -v python "$ROOT_DIR/code/research_propagation/quantize_consumer_projected.py" \
    --model "$MODEL" --output-dir "$RAW_MODEL_DIR" \
    --mode loq --dataset NeelNanda/pile-10k \
    --bits 3 --group-size 128 --seqlen 2048 --nsamples 128 \
    --iters "$ITERS" --batch-size "$BATCH_SIZE" --device-map 0 \
    --seed 42 --force-llm-mode --trust-remote-code --deterministic \
    --enable-alg-ext --qdq-displacement-budget 0.10 --qdq-metric weight \
    --qdq-samples-per-layer 4096 --qdq-grid-steps 16 \
    --last-block model.layers.31
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

PYTHONPATH="$ROOT_DIR/code" python "$ROOT_DIR/code/public_baselines/clean_autoround_qwen35_checkpoint.py" \
  --source "$RAW_MODEL_DIR" --output "$MODEL_DIR" \
  2>&1 | tee "$RESULT_ROOT/clean_export.log"
RAW_ARCHIVE="/tmp/perblock_qwen35_qdq_${RUN_STAMP}_raw"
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

python "$ROOT_DIR/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 \
  --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"

python "$ROOT_DIR/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

python "$ROOT_DIR/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method "QDQ-W3A16-G128-symmetric" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python "$ROOT_DIR/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key "qwen35_9b_qdq_w3g128_${RUN_STAMP}" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 \
  --dtype bfloat16 --batch-size "$BATCH_SIZE" --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT" "$STARTED" <<'PY'
import json, sys, time
from pathlib import Path
root = Path(sys.argv[1])
payload = {
    "model": "/data01/datasets/Qwen3.5-9B",
    "method": "QDQ-consumer-constrained-W3A16-G128",
    "checkpoint": str(root / "model"),
    "protocol": {
        "weight_quantization": "QDQ/LOQ W3A16 symmetric group-size 128",
        "calibration": "NeelNanda/pile-10k, 128 samples x 2048 tokens",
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

rm -rf "$RESULT_ROOT/tmp" "$RESULT_ROOT/accelerate_offload"
echo "completed: $RESULT_ROOT"
