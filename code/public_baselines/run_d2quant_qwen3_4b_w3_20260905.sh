#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_d2quant_3dd04ae
EXPECTED_COMMIT=3dd04ae89c966163ad6d8338dfac812e4390b4ed
ENV_PYTHON=/data01/home/xuzk/anaconda3/envs/qtip_qwen/bin/python
MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
DATA_ROOT="$SCRIPT_DIR/d2quant_data"
PATCH_FILE="$SCRIPT_DIR/patches/d2quant_qwen3_transformers452.patch"
RESULT_ROOT="$SCRIPT_DIR/results/d2quant_qwen3_4b_w3_128x2048_i15_retry1_20260905"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi

for required in \
  "$ENV_PYTHON" \
  "$EXTERNAL_ROOT/main.py" \
  "$MODEL/config.json" \
  "$DATA_ROOT/wikitext/traindata/dataset_info.json" \
  "$DATA_ROOT/wikitext/testdata/dataset_info.json" \
  "$PATCH_FILE"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export D2QUANT_DATA_ROOT="$DATA_ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code:$EXTERNAL_ROOT"

"$ENV_PYTHON" "$SCRIPT_DIR/run_d2quant_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --expected-commit "$EXPECTED_COMMIT" \
  --compatibility-patch "$PATCH_FILE" \
  --model "$MODEL" \
  --model-key qwen3_4b_instruct_w3_d2quant \
  --data-root "$DATA_ROOT" \
  --output-dir "$RESULT_ROOT/run" \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --num-samples 128 \
  --num-iters 15 \
  --seed 42 \
  --task-batch-size 8 \
  --ppl-fail-threshold 100 \
  >"$RESULT_ROOT/runner.log" 2>&1

dac_bias_elements=$((37 * 2560))
python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" \
  --method D2Quant-W3A16-G128-asymmetric-equivalent \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --extra-transform-elements "$dac_bias_elements" \
  --transform-bits 16 \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

python - "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
summary = json.loads((root / "run/summary.json").read_text())
bits = json.loads((root / "effective_bitwidth.json").read_text())
payload = {
    "status": summary["status"],
    "ppl": summary["ppl"],
    "six_task_macro": summary["six_task_macro"],
    "equivalent_average_bits": bits["algorithmic"]["effective_average_bits"],
    "checkpoint_saved": summary["checkpoint_saved"],
    "elapsed_seconds": summary["elapsed_seconds"],
}
(root / "final_summary.json").write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps(payload, indent=2))
PY
