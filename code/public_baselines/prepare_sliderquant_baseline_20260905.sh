#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXTERNAL_ROOT=/tmp/perblock_sliderquant_bf2641e
EXPECTED_COMMIT=bf2641ece550d5f6edb0028c2ae8b0ee658bc9bf
REPOSITORY=https://github.com/deep-optimization/SliderQuant.git
PATCH_FILE="$SCRIPT_DIR/patches/sliderquant_qwen3_transformers452_localdata.patch"
ENV_PYTHON=/data01/home/xuzk/anaconda3/envs/qtip_qwen/bin/python
DATA_ROOT="$SCRIPT_DIR/d2quant_data"

if [[ ! -x "$ENV_PYTHON" ]]; then
  echo "missing existing qtip_qwen Python: $ENV_PYTHON" >&2
  exit 1
fi

if [[ ! -d "$EXTERNAL_ROOT/.git" ]]; then
  git clone "$REPOSITORY" "$EXTERNAL_ROOT"
fi

actual_commit=$(git -C "$EXTERNAL_ROOT" rev-parse HEAD)
if [[ "$actual_commit" != "$EXPECTED_COMMIT" ]]; then
  echo "SliderQuant commit mismatch: $actual_commit != $EXPECTED_COMMIT" >&2
  exit 1
fi

if git -C "$EXTERNAL_ROOT" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
  :
elif git -C "$EXTERNAL_ROOT" apply --check "$PATCH_FILE" >/dev/null 2>&1; then
  git -C "$EXTERNAL_ROOT" apply "$PATCH_FILE"
else
  echo "SliderQuant compatibility patch neither applies nor is already applied" >&2
  exit 1
fi

for required in \
  "$DATA_ROOT/wikitext/traindata/dataset_info.json" \
  "$DATA_ROOT/wikitext/testdata/dataset_info.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing local WikiText-2 data: $required" >&2
    exit 1
  fi
done

PYTHONPATH="$EXTERNAL_ROOT" "$ENV_PYTHON" - <<'PY'
import torch
import transformers
from quantize.sliderquant import sliderquant

assert torch.cuda.is_available()
assert torch.__version__.startswith("2.4.")
assert transformers.__version__.startswith("4.52.")
assert sliderquant is not None
print("SliderQuant imports verified")
PY

echo "SliderQuant baseline ready: $EXTERNAL_ROOT"
echo "WikiText-2 data ready: $DATA_ROOT"
