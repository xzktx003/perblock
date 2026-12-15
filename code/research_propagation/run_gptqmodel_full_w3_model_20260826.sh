#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID [QUANT_BATCH_SIZE] [EVAL_BATCH_SIZE]" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
QUANT_BATCH_SIZE=${4:-2}
EVAL_BATCH_SIZE=${5:-8}
RUN_STAMP=${PERBLOCK_RUN_STAMP:-20260826}
DELETE_CHECKPOINT=${PERBLOCK_DELETE_CHECKPOINT_AFTER_EVAL:-0}
if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi
if [[ ! "$RUN_STAMP" =~ ^[0-9]{8}(-[0-9]{6})?$ ]]; then
  echo "PERBLOCK_RUN_STAMP must be YYYYMMDD or YYYYMMDD-HHMMSS" >&2
  exit 2
fi
if [[ "$DELETE_CHECKPOINT" != 0 && "$DELETE_CHECKPOINT" != 1 ]]; then
  echo "PERBLOCK_DELETE_CHECKPOINT_AFTER_EVAL must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$QUANT_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "QUANT_BATCH_SIZE must be a positive integer" >&2
  exit 2
fi
if [[ ! "$EVAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_BATCH_SIZE must be a positive integer" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_gptqmodel_full_128x2048_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"
CALIBRATION="$RESULT_ROOT/pile_128x2048_s42.jsonl"
OFFLOAD_DIR="$RESULT_ROOT/gptq_offload"
C4_ARROW=${PERBLOCK_C4_ARROW:-/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow}
EXTERNAL_MODEL_DIR=""
if [[ -n "${PERBLOCK_CHECKPOINT_ROOT:-}" ]]; then
  if [[ "$PERBLOCK_CHECKPOINT_ROOT" != /* ]]; then
    echo "PERBLOCK_CHECKPOINT_ROOT must be an absolute path" >&2
    exit 2
  fi
  EXTERNAL_MODEL_DIR="$PERBLOCK_CHECKPOINT_ROOT/${MODEL_TAG}_w3_gptqmodel_full_128x2048_${RUN_STAMP}/model"
fi

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "model config not found: $MODEL/config.json" >&2
  exit 1
fi
if [[ ! -f "$C4_ARROW" ]]; then
  echo "C4 arrow not found: $C4_ARROW" >&2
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

python - "$MODEL" "$RESULT_ROOT" "$RESULT_ROOT/storage_gate.json" <<'PY'
import json
from pathlib import Path
import shutil
import sys

model = Path(sys.argv[1]).resolve()
result_root = Path(sys.argv[2]).resolve()
output = Path(sys.argv[3])
checkpoint_bytes = sum(
    path.stat().st_size for path in model.glob("*.safetensors") if path.is_file()
)
if checkpoint_bytes <= 0:
    raise SystemExit(f"no safetensors payload under {model}")
free_bytes = shutil.disk_usage(result_root).free
required_free_bytes = 2 * checkpoint_bytes + 32 * 1024**3
payload = {
    "checkpoint_bytes": checkpoint_bytes,
    "free_bytes": free_bytes,
    "required_free_bytes": required_free_bytes,
    "passed": free_bytes >= required_free_bytes,
    "rationale": "reserve two source-payload equivalents plus 32 GiB for offload, packed output, and logs",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
if not payload["passed"]:
    raise SystemExit("insufficient disk for checkpoint-backed GPTQ quantization")
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" "$QUANT_BATCH_SIZE" "$EVAL_BATCH_SIZE" <<'PY'
import importlib.metadata
import json
import sys
import time
from pathlib import Path

output, model, model_tag, gpu, quant_batch, eval_batch = sys.argv[1:]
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
        "task_batch_size": int(eval_batch),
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
    --offload-dir "$OFFLOAD_DIR" \
    --seed 42 \
    --trust-remote-code
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

if [[ ! -f "$MODEL_DIR/gptqmodel_v7_metadata.json" ]]; then
  echo "missing GPTQModel metadata after quantization" >&2
  exit 1
fi
cp "$MODEL_DIR/gptqmodel_v7_metadata.json" "$RESULT_ROOT/gptqmodel_v7_metadata.json"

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

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 \
  --c4-arrow "$C4_ARROW" \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --device cuda:0 \
  --dtype bfloat16 \
  --loader gptqmodel \
  --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "${MODEL_TAG}_w3_gptqmodel_full" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size "$EVAL_BATCH_SIZE" \
  --loader gptqmodel \
  --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" \
  --method GPTQModel-v7-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - \
  "$RESULT_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/c4_ppl_128x2048.json" \
  "$RESULT_ROOT/six_tasks_full.json" \
  "$RESULT_ROOT/effective_bitwidth.json" \
  "$RESULT_ROOT/quality_gate.json" <<'PY'
import json
import math
import sys
from pathlib import Path

ppl_path, c4_path, tasks_path, bits_path, output_path = map(Path, sys.argv[1:])
ppl_payload = json.loads(ppl_path.read_text(encoding="utf-8"))
ppl = float(ppl_payload["perplexity"])
if not math.isfinite(ppl):
    raise SystemExit(f"non-finite PPL: {ppl}")
c4_payload = json.loads(c4_path.read_text(encoding="utf-8"))
c4_ppl = float(c4_payload["perplexity"])
if not math.isfinite(c4_ppl):
    raise SystemExit(f"non-finite C4 PPL: {c4_ppl}")
tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
if not tasks.get("complete") or int(tasks.get("completed_tasks", 0)) != 6:
    raise SystemExit("six-task evaluation did not complete")
bits = json.loads(bits_path.read_text(encoding="utf-8"))
algorithmic = float(bits["algorithmic"]["effective_average_bits"])
packed = float(bits["packed_checkpoint"]["effective_average_bits"])
if not math.isfinite(algorithmic) or algorithmic <= 0:
    raise SystemExit(f"invalid algorithmic effective bits: {algorithmic}")
if not math.isfinite(packed) or packed <= 0:
    raise SystemExit(f"invalid packed effective bits: {packed}")
if packed > 16.1:
    raise SystemExit(f"unexpected GPTQ packed effective bits: {packed}")
payload = {
    "passed": True,
    "wikitext2_perplexity": ppl,
    "c4_perplexity": c4_ppl,
    "six_tasks_complete": True,
    "algorithmic_average_bits": algorithmic,
    "packed_average_bits": packed,
    "packed_bit_overhead": packed - algorithmic,
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

if [[ "$DELETE_CHECKPOINT" == 1 ]]; then
  python - "$MODEL_DIR" "$RESULT_ROOT/checkpoint_cleanup.json" "$RESULT_ROOT" "$EXTERNAL_MODEL_DIR" <<'PY'
import json
from pathlib import Path
import shutil
import sys

model_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
result_root = Path(sys.argv[3]).resolve()
external_model = sys.argv[4]
if not model_path.exists():
    raise SystemExit(f"checkpoint is missing before cleanup: {model_path}")
resolved = model_path.resolve()
allowed = {(result_root / "model").resolve()}
if external_model:
    allowed.add(Path(external_model).resolve())
if resolved not in allowed:
    raise SystemExit(f"refusing unexpected checkpoint cleanup target: {resolved}")
for required in ("config.json", "quantize_config.json"):
    if not (resolved / required).is_file():
        raise SystemExit(f"refusing incomplete GPTQ checkpoint cleanup: {required}")
if not list(resolved.glob("*.safetensors")):
    raise SystemExit("refusing checkpoint cleanup without safetensors payload")
removed_bytes = sum(
    entry.stat().st_size for entry in resolved.rglob("*") if entry.is_file()
)
was_symlink = model_path.is_symlink()
shutil.rmtree(resolved)
if was_symlink:
    model_path.unlink()
payload = {
    "removed_path": str(resolved),
    "removed_symlink": str(model_path) if was_symlink else None,
    "removed_bytes": removed_bytes,
    "recoverable": False,
    "reason": "formal PPL, six-task evaluation, and packed-bit audit passed",
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
fi

python - "$RESULT_ROOT/run_protocol.json" "$RESULT_ROOT/quality_gate.json" "$RESULT_ROOT/checkpoint_cleanup.json" <<'PY'
import json
import sys
import time
from pathlib import Path

path, gate_path, cleanup_path = map(Path, sys.argv[1:])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["quality_gate"] = json.loads(gate_path.read_text(encoding="utf-8"))
payload["checkpoint_cleanup"] = (
    json.loads(cleanup_path.read_text(encoding="utf-8"))
    if cleanup_path.is_file()
    else None
)
payload["completed_at_unix"] = time.time()
payload["completed"] = True
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
