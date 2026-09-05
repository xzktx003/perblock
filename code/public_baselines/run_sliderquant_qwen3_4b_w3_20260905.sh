#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_sliderquant_bf2641e
EXPECTED_COMMIT=bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf
ENV_ROOT=/data01/home/xuzk/anaconda3/envs/qtip_qwen
MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
CONFIG="$SCRIPT_DIR/sliderquant_qwen3_4b_w3_formal_20260905.yaml"
DATA_ROOT="$SCRIPT_DIR/d2quant_data"
PATCH_FILE="$SCRIPT_DIR/patches/sliderquant_qwen3_transformers452_localdata.patch"
RESULT_ROOT="$SCRIPT_DIR/results/sliderquant_qwen3_4b_w3_128x2048_e20_20260905"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/training"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export SLIDERQUANT_DATA_ROOT="$DATA_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code:$EXTERNAL_ROOT"

"$ENV_ROOT/bin/torchrun" --nproc-per-node=1 --master-port=29538 \
  "$EXTERNAL_ROOT/main.py" \
  --config "$CONFIG" \
  --output_dir "$RESULT_ROOT/training" \
  --use_ddp \
  >"$RESULT_ROOT/training.log" 2>&1

"$ENV_ROOT/bin/python" "$SCRIPT_DIR/run_sliderquant_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --expected-commit "$EXPECTED_COMMIT" \
  --compatibility-patch "$PATCH_FILE" \
  --config "$CONFIG" \
  --model "$MODEL" \
  --model-key qwen3_4b_instruct_w3_sliderquant \
  --data-root "$DATA_ROOT" \
  --training-output-dir "$RESULT_ROOT/training" \
  --output-dir "$RESULT_ROOT/eval" \
  --task-batch-size 8 \
  --ppl-fail-threshold 100 \
  --eval-calibration-samples 2 \
  >"$RESULT_ROOT/eval.log" 2>&1

python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" \
  --method SliderQuant-W3A16-G128-asymmetric-equivalent \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

python - "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
summary = json.loads((root / "eval/summary.json").read_text())
bits = json.loads((root / "effective_bitwidth.json").read_text())
payload = {
    "status": summary["status"],
    "ppl": summary["ppl"],
    "six_task_macro": summary["six_task_macro"],
    "equivalent_average_bits": bits["algorithmic"]["effective_average_bits"],
    "offline_checkpoint_saved": summary["checkpoint_saved"],
    "packed_checkpoint_saved": summary["packed_checkpoint_saved"],
    "evaluation_elapsed_seconds": summary["elapsed_seconds"],
}
(root / "final_summary.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(payload, indent=2))
PY
