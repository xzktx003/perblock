#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 7 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID ITERS [BATCH_SIZE] [DISABLE_OPT_RTN:0|1] [FORMAT]" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
ITERS=$4
BATCH_SIZE=${5:-8}
DISABLE_OPT_RTN=${6:-0}
FORMAT=${7:-auto_round}
RUN_STAMP=${PERBLOCK_RUN_STAMP:-20260904}
DELETE_CHECKPOINT=${PERBLOCK_DELETE_CHECKPOINT_AFTER_EVAL:-1}
PPL_SANITY_MAX=${PERBLOCK_PPL_SANITY_MAX:-100}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_autoround_reference_i${ITERS}_${FORMAT}_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"

for value in "$ITERS" "$BATCH_SIZE"; do
  if [[ ! "$value" =~ ^[0-9]+$ ]]; then
    echo "ITERS and BATCH_SIZE must be non-negative integers" >&2
    exit 2
  fi
done
if [[ "$BATCH_SIZE" == 0 ]]; then
  echo "BATCH_SIZE must be positive" >&2
  exit 2
fi
if [[ "$DISABLE_OPT_RTN" != 0 && "$DISABLE_OPT_RTN" != 1 ]]; then
  echo "DISABLE_OPT_RTN must be 0 or 1" >&2
  exit 2
fi
if [[ "$FORMAT" != auto_round && "$FORMAT" != auto_gptq ]]; then
  echo "FORMAT must be auto_round or auto_gptq" >&2
  exit 2
fi
if [[ "$ITERS" == 0 && "$DISABLE_OPT_RTN" != 1 ]]; then
  echo "ITERS=0 requires DISABLE_OPT_RTN=1" >&2
  exit 2
fi
if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "model config not found: $MODEL/config.json" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT/tmp" "$RESULT_ROOT/accelerate_offload"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$RESULT_ROOT/tmp"
export AR_WORK_SPACE="$RESULT_ROOT/accelerate_offload"

python "$SCRIPT_DIR/model_identity.py" \
  --model "$MODEL" --model-tag "$MODEL_TAG" --require-size-tag \
  --output "$RESULT_ROOT/model_identity.json" \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

python - "$MODEL" "$RESULT_ROOT/storage_gate.json" <<'PY'
import json
from pathlib import Path
import shutil
import sys
model = Path(sys.argv[1]); output = Path(sys.argv[2])
source_bytes = sum(path.stat().st_size for path in model.glob("*.safetensors"))
free_bytes = shutil.disk_usage(output.parent).free
required = 2 * source_bytes + 32 * 1024**3
payload = {"source_bytes": source_bytes, "free_bytes": free_bytes, "required_free_bytes": required, "passed": free_bytes >= required}
output.write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps(payload, indent=2))
if not payload["passed"]: raise SystemExit("insufficient disk")
PY

EXTRA_ARGS=()
if [[ "$DISABLE_OPT_RTN" == 1 ]]; then EXTRA_ARGS+=(--disable-opt-rtn); fi
STARTED=$(date +%s)
{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_autoround_reference.py" \
    --model "$MODEL" --output-dir "$MODEL_DIR" --device-map 0 \
    --bits 3 --group-size 128 --dataset NeelNanda/pile-10k \
    --seqlen 2048 --nsamples 128 --iters "$ITERS" --batch-size "$BATCH_SIZE" \
    --seed 42 --low-gpu-mem-usage --format "$FORMAT" "${EXTRA_ARGS[@]}"
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

LOADER_ARGS=()
if [[ "$FORMAT" == auto_gptq ]]; then LOADER_ARGS+=(--loader gptqmodel --gptq-backend torch); fi
python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 "${LOADER_ARGS[@]}" \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method "AutoRound-reference-i${ITERS}-W3A16-G128-symmetric" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT" "$PPL_SANITY_MAX" "$STARTED" "$ITERS" "$FORMAT" <<'PY'
import json
from pathlib import Path
import sys
import time
root = Path(sys.argv[1]); limit = float(sys.argv[2]); started = int(sys.argv[3]); iters = int(sys.argv[4]); fmt = sys.argv[5]
ppl = float(json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"])
payload = {"diagnostic_completed": True, "ppl": ppl, "ppl_sanity_max": limit, "quality_sanity_passed": ppl <= limit, "iters": iters, "format": fmt, "elapsed_seconds": time.time() - started}
(root / "diagnostic_gate.json").write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps(payload, indent=2))
PY

if [[ "$DELETE_CHECKPOINT" == 1 ]]; then
  python - "$MODEL_DIR" "$RESULT_ROOT/checkpoint_cleanup.json" "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import shutil
import sys
target = Path(sys.argv[1]).resolve(); output = Path(sys.argv[2]); root = Path(sys.argv[3]).resolve()
if target != (root / "model").resolve(): raise SystemExit(f"refusing unexpected cleanup target: {target}")
for name in ("config.json", "quantization_config.json"):
    if not (target / name).is_file(): raise SystemExit(f"incomplete reference checkpoint: {name}")
removed_bytes = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
shutil.rmtree(target)
payload = {"removed_path": str(target), "removed_bytes": removed_bytes, "recoverable": False, "reason": "AutoRound reference PPL and bit audit completed"}
output.write_text(json.dumps(payload, indent=2) + "\n"); print(json.dumps(payload, indent=2))
PY
fi

python - "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import shutil
import sys
root = Path(sys.argv[1]).resolve(); removed = []
for name in ("tmp", "accelerate_offload"):
    target = (root / name).resolve()
    if target.parent != root: raise SystemExit(f"refusing unexpected temp path: {target}")
    if target.exists():
        size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file()); shutil.rmtree(target); removed.append({"path": str(target), "removed_bytes": size})
(root / "temp_cleanup.json").write_text(json.dumps({"removed": removed, "recoverable": False}, indent=2) + "\n")
PY

echo "completed: $RESULT_ROOT"
