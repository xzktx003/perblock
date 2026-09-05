#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXTERNAL_ROOT=/tmp/perblock_d2quant_3dd04ae
EXPECTED_COMMIT=3dd04ae89c966163ad6d8338dfac812e4390b4ed
REPOSITORY=https://github.com/XIANGLONGYAN/D2Quant.git
PATCH_FILE="$SCRIPT_DIR/patches/d2quant_qwen3_transformers452.patch"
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
  echo "D2Quant commit mismatch: $actual_commit != $EXPECTED_COMMIT" >&2
  exit 1
fi

if git -C "$EXTERNAL_ROOT" apply --reverse --check "$PATCH_FILE" >/dev/null 2>&1; then
  :
elif git -C "$EXTERNAL_ROOT" apply --check "$PATCH_FILE" >/dev/null 2>&1; then
  git -C "$EXTERNAL_ROOT" apply "$PATCH_FILE"
else
  echo "D2Quant compatibility patch neither applies nor is already applied" >&2
  exit 1
fi

PYTHONPATH="$EXTERNAL_ROOT" "$ENV_PYTHON" - <<'PY'
import fast_hadamard_transform
import torch
import transformers
from d2quant.quantization import DualScaleQuantizer3Bit

assert torch.cuda.is_available()
assert tuple(int(part) for part in transformers.__version__.split(".")[:2]) >= (4, 52)
assert DualScaleQuantizer3Bit is not None
print("D2Quant imports verified")
PY

if [[ ! -f "$DATA_ROOT/wikitext/testdata/dataset_info.json" || \
      ! -f "$DATA_ROOT/wikitext/traindata/dataset_info.json" ]]; then
  "$ENV_PYTHON" "$EXTERNAL_ROOT/prepare_data.py" \
    --data_root "$DATA_ROOT" \
    --datasets wikitext
fi

"$ENV_PYTHON" - "$DATA_ROOT/provenance.json" "$EXPECTED_COMMIT" "$REPOSITORY" <<'PY'
import importlib.metadata
import json
from pathlib import Path
import sys

output, commit, repository = sys.argv[1:]
payload = {
    "repository": repository,
    "commit": commit,
    "datasets": {
        "calibration": "wikitext-2-raw-v1:train",
        "perplexity": "wikitext-2-raw-v1:test",
    },
    "environment": {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "datasets", "lm_eval")
    },
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "D2Quant baseline ready: $EXTERNAL_ROOT"
echo "WikiText-2 data ready: $DATA_ROOT"
