#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 6 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID [BATCH_SIZE] [LOW_GPU_MEM:0|1] [EVAL_BATCH_SIZE]" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
BATCH_SIZE=${4:-8}
LOW_GPU_MEM=${5:-0}
EVAL_BATCH_SIZE=${6:-8}
RUN_STAMP=${PERBLOCK_RUN_STAMP:-20260825}
DELETE_CHECKPOINT=${PERBLOCK_DELETE_CHECKPOINT_AFTER_EVAL:-0}

if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi
if [[ "$LOW_GPU_MEM" != 0 && "$LOW_GPU_MEM" != 1 ]]; then
  echo "LOW_GPU_MEM must be 0 or 1" >&2
  exit 2
fi
if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "BATCH_SIZE must be a positive integer" >&2
  exit 2
fi
if [[ ! "$EVAL_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_BATCH_SIZE must be a positive integer" >&2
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

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_autoround_full_128x2048_i200_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"
TMP_ROOT="$RESULT_ROOT/tmp"
ACCELERATE_OFFLOAD="$RESULT_ROOT/accelerate_offload"
EXTERNAL_MODEL_DIR=""
if [[ -n "${PERBLOCK_CHECKPOINT_ROOT:-}" ]]; then
  if [[ "$PERBLOCK_CHECKPOINT_ROOT" != /* ]]; then
    echo "PERBLOCK_CHECKPOINT_ROOT must be an absolute path" >&2
    exit 2
  fi
  EXTERNAL_MODEL_DIR="$PERBLOCK_CHECKPOINT_ROOT/${MODEL_TAG}_w3_autoround_full_128x2048_i200_${RUN_STAMP}/model"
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
    "rationale": "reserve two source-payload equivalents plus 32 GiB for block offload, packed output, and logs",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
if not payload["passed"]:
    raise SystemExit("insufficient disk for low-memory AutoRound quantization")
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMP_ROOT" "$ACCELERATE_OFFLOAD"
export TMPDIR="$TMP_ROOT"
export AR_WORK_SPACE="$ACCELERATE_OFFLOAD"

LOW_GPU_ARGS=()
if [[ "$LOW_GPU_MEM" == 1 ]]; then
  LOW_GPU_ARGS+=(--low-gpu-mem-usage)
fi

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" \
  "$BATCH_SIZE" "$LOW_GPU_MEM" "$EVAL_BATCH_SIZE" "$REPO_ROOT" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

output, model, model_tag, gpu, batch, low_gpu, eval_batch, repo_root = sys.argv[1:]
payload = {
    "purpose": "cross_scale_full_budget_autoround_w3_baseline",
    "model": model,
    "model_tag": model_tag,
    "format": "symmetric_integer_W3A16_group128",
    "calibration": {
        "dataset": "NeelNanda/pile-10k",
        "samples": 128,
        "sequence_length": 2048,
        "iterations": 200,
        "batch_size": int(batch),
        "seed": 42,
    },
    "evaluation": {
        "ppl_dataset": "wikitext-2-raw-v1:test",
        "ppl_sequence_length": 2048,
        "task_batch_size": int(eval_batch),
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

# Some server images do not install GNU time at /usr/bin/time. Keep verbose
# resource accounting where available, and fall back to Bash's portable timer.
if [[ -x /usr/bin/time ]]; then
  TIME_PREFIX=(/usr/bin/time -v)
else
  TIME_PREFIX=("$BASH" -c 'time -p "$@"' bash-time)
fi

{
  "${TIME_PREFIX[@]}" python "$SCRIPT_DIR/quantize_consumer_projected.py" \
    --model "$MODEL" \
    --output-dir "$MODEL_DIR" \
    --mode mse \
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
    "${LOW_GPU_ARGS[@]}"
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

for metadata in exp_config.json quantization_config.json; do
  if [[ ! -f "$MODEL_DIR/$metadata" ]]; then
    echo "missing AutoRound metadata after quantization: $metadata" >&2
    exit 1
  fi
  cp "$MODEL_DIR/$metadata" "$RESULT_ROOT/$metadata"
done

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
  --model-key "${MODEL_TAG}_w3_autoround_full" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size "$EVAL_BATCH_SIZE" \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" \
  --method AutoRound-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - \
  "$RESULT_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/six_tasks_full.json" \
  "$RESULT_ROOT/effective_bitwidth.json" \
  "$RESULT_ROOT/quality_gate.json" <<'PY'
import json
import math
import sys
from pathlib import Path

ppl_path, tasks_path, bits_path, output_path = map(Path, sys.argv[1:])
ppl = float(json.loads(ppl_path.read_text(encoding="utf-8"))["perplexity"])
if not math.isfinite(ppl):
    raise SystemExit(f"non-finite PPL: {ppl}")
tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
if not tasks.get("complete") or int(tasks.get("completed_tasks", 0)) != 6:
    raise SystemExit("six-task evaluation did not complete")
bits = json.loads(bits_path.read_text(encoding="utf-8"))
algorithmic = float(bits["algorithmic"]["effective_average_bits"])
packed = float(bits["packed_checkpoint"]["effective_average_bits"])
if packed < algorithmic or packed - algorithmic > 0.1:
    raise SystemExit(
        f"unexpected AutoRound packed-bit overhead: algorithmic={algorithmic}, packed={packed}"
    )
payload = {
    "passed": True,
    "perplexity": ppl,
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
for required in ("config.json", "quantization_config.json", "exp_config.json"):
    if not (resolved / required).is_file():
        raise SystemExit(f"refusing incomplete AutoRound checkpoint cleanup: {required}")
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

python - "$TMP_ROOT" "$ACCELERATE_OFFLOAD" "$RESULT_ROOT/temp_cleanup.json" "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import shutil
import sys

tmp_root, accelerate_root, output, result_root = map(Path, sys.argv[1:])
result_root = result_root.resolve()
removed = []
for target in (tmp_root, accelerate_root):
    if not target.exists():
        continue
    resolved = target.resolve()
    if resolved.parent != result_root:
        raise SystemExit(f"refusing unexpected temporary cleanup target: {resolved}")
    removed_bytes = sum(
        entry.stat().st_size for entry in resolved.rglob("*") if entry.is_file()
    )
    shutil.rmtree(resolved)
    removed.append({"path": str(resolved), "removed_bytes": removed_bytes})
payload = {"removed": removed, "recoverable": False, "reason": "formal quality gate passed"}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

python - "$RESULT_ROOT/run_protocol.json" "$RESULT_ROOT/quality_gate.json" "$RESULT_ROOT/checkpoint_cleanup.json" "$RESULT_ROOT/temp_cleanup.json" <<'PY'
import json
import sys
import time
from pathlib import Path

path, gate_path, cleanup_path, temp_cleanup_path = map(Path, sys.argv[1:])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["quality_gate"] = json.loads(gate_path.read_text(encoding="utf-8"))
payload["checkpoint_cleanup"] = (
    json.loads(cleanup_path.read_text(encoding="utf-8"))
    if cleanup_path.is_file()
    else None
)
payload["temporary_cleanup"] = json.loads(temp_cleanup_path.read_text(encoding="utf-8"))
payload["completed_at_unix"] = time.time()
payload["completed"] = True
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
