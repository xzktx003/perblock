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
LOW_GPU_MEM=${5:-1}
EVAL_BATCH_SIZE=${6:-1}
NSAMPLES=${PERBLOCK_NSAMPLES:-128}
ITERS=${PERBLOCK_ITERS:-200}
RUN_STAMP=${PERBLOCK_RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}
PPL_SANITY_MAX=${PERBLOCK_PPL_SANITY_MAX:-100}
RUN_SIX_TASKS=${PERBLOCK_RUN_SIX_TASKS:-1}
DELETE_CHECKPOINT=${PERBLOCK_DELETE_CHECKPOINT_AFTER_EVAL:-0}

if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
  exit 2
fi
for value in "$BATCH_SIZE" "$EVAL_BATCH_SIZE" "$NSAMPLES" "$ITERS"; do
  if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "batch sizes, NSAMPLES, and ITERS must be positive integers" >&2
    exit 2
  fi
done
for value in "$LOW_GPU_MEM" "$RUN_SIX_TASKS" "$DELETE_CHECKPOINT"; do
  if [[ "$value" != 0 && "$value" != 1 ]]; then
    echo "boolean switches must be 0 or 1" >&2
    exit 2
  fi
done
if [[ ! "$RUN_STAMP" =~ ^[0-9]{8}(-[0-9]{6})?$ ]]; then
  echo "PERBLOCK_RUN_STAMP must be YYYYMMDD or YYYYMMDD-HHMMSS" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_dprq_candidate_${NSAMPLES}x2048_i${ITERS}_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"
TMP_ROOT="$RESULT_ROOT/tmp"
OFFLOAD_ROOT="$RESULT_ROOT/accelerate_offload"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "model config not found: $MODEL/config.json" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT" "$TMP_ROOT" "$OFFLOAD_ROOT"
python "$SCRIPT_DIR/model_identity.py" \
  --model "$MODEL" --model-tag "$MODEL_TAG" --require-size-tag \
  --output "$RESULT_ROOT/model_identity.json" \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

python - "$MODEL" "$RESULT_ROOT/storage_gate.json" <<'PY'
import json
from pathlib import Path
import shutil
import sys

model = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
source_bytes = sum(path.stat().st_size for path in model.glob("*.safetensors"))
free_bytes = shutil.disk_usage(output.parent).free
required = 2 * source_bytes + 32 * 1024**3
payload = {
    "source_bytes": source_bytes,
    "free_bytes": free_bytes,
    "required_free_bytes": required,
    "passed": source_bytes > 0 and free_bytes >= required,
    "rationale": "reserve two source-payload equivalents plus 32 GiB for packed output and block offload",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
if not payload["passed"]:
    raise SystemExit("insufficient disk for DPRQ candidate generation")
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$TMP_ROOT"
export AR_WORK_SPACE="$OFFLOAD_ROOT"

LOW_GPU_ARGS=()
if [[ "$LOW_GPU_MEM" == 1 ]]; then LOW_GPU_ARGS+=(--low-gpu-mem-usage); fi

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" \
  "$BATCH_SIZE" "$LOW_GPU_MEM" "$EVAL_BATCH_SIZE" "$NSAMPLES" "$ITERS" \
  "$RUN_SIX_TASKS" "$PPL_SANITY_MAX" "$REPO_ROOT" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import time

(
    output, model, model_tag, gpu, batch, low_gpu, eval_batch, nsamples,
    iters, run_tasks, ppl_limit, repo_root,
) = sys.argv[1:]
payload = {
    "purpose": "deployment_projected_risk_certification_candidate_generation",
    "model": model,
    "model_tag": model_tag,
    "quantization": "symmetric_integer_W3A16_group128",
    "packed_format": "auto_gptq",
    "method": {
        "name": "DPRQ candidate generator",
        "objective": "middle_huber_terminal_band_rkl_fkl",
        "initializer": "activation_imatrix_scale_search",
        "deployment_constraint": "anchor_error_normalized_post_qdq_displacement",
        "qdq_budget": 0.10,
        "qdq_metric": "weight",
        "trainable_scope": "rounding_clipping_scale_only",
        "original_model_weights_frozen": True,
    },
    "calibration": {
        "dataset": "NeelNanda/pile-10k",
        "samples": int(nsamples),
        "sequence_length": 2048,
        "iterations": int(iters),
        "batch_size": int(batch),
        "seed": 42,
    },
    "evaluation": {
        "ppl_dataset": "wikitext-2-raw-v1:test",
        "ppl_sequence_length": 2048,
        "ppl_sanity_max": float(ppl_limit),
        "six_tasks_requested": bool(int(run_tasks)),
        "task_batch_size": int(eval_batch),
        "loader": "gptqmodel",
        "backend": "torch",
    },
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "low_gpu_mem_usage": bool(int(low_gpu)),
    "repo_commit_at_start": subprocess.check_output(
        ["git", "-C", repo_root, "rev-parse", "HEAD"], text=True
    ).strip(),
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$RESULT_ROOT/gpu_before.csv"

{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_consumer_projected.py" \
    --model "$MODEL" --output-dir "$MODEL_DIR" --mode loq \
    --dataset NeelNanda/pile-10k --bits 3 --group-size 128 \
    --seqlen 2048 --nsamples "$NSAMPLES" --iters "$ITERS" \
    --batch-size "$BATCH_SIZE" --device-map 0 --seed 42 \
    --force-llm-mode --deterministic --enable-alg-ext \
    --qdq-displacement-budget 0.10 --qdq-metric weight \
    --qdq-samples-per-layer 4096 --qdq-grid-steps 16 \
    --export-format auto_gptq "${LOW_GPU_ARGS[@]}"
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

for metadata in config.json quantize_config.json quantization_config.json exp_config.json; do
  if [[ -f "$MODEL_DIR/$metadata" ]]; then
    cp "$MODEL_DIR/$metadata" "$RESULT_ROOT/$metadata"
  fi
done
if [[ ! -f "$RESULT_ROOT/exp_config.json" ]]; then
  echo "missing DPRQ experiment metadata after quantization" >&2
  exit 1
fi
if [[ ! -f "$RESULT_ROOT/quantize_config.json" && ! -f "$RESULT_ROOT/quantization_config.json" ]]; then
  echo "missing packed quantization metadata after quantization" >&2
  exit 1
fi

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  --loader gptqmodel --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method DPRQ-candidate-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

set +e
python "$SCRIPT_DIR/ppl_sanity_gate.py" \
  --candidate "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --max-ppl "$PPL_SANITY_MAX" --output "$RESULT_ROOT/ppl_sanity_gate.json" \
  2>&1 | tee "$RESULT_ROOT/ppl_sanity_gate.log"
PPL_GATE_STATUS=${PIPESTATUS[0]}
set -e

SIX_TASKS_COMPLETED=0
if [[ "$PPL_GATE_STATUS" == 0 && "$RUN_SIX_TASKS" == 1 ]]; then
  python "$SCRIPT_DIR/evaluate_six_tasks.py" \
    --model "$MODEL_DIR" --model-key "${MODEL_TAG}_w3_dprq_candidate" \
    --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
    --batch-size "$EVAL_BATCH_SIZE" --loader gptqmodel --gptq-backend torch \
    2>&1 | tee "$RESULT_ROOT/six_tasks.log"
  SIX_TASKS_COMPLETED=1
elif [[ "$PPL_GATE_STATUS" != 0 ]]; then
  echo "PPL sanity gate rejected the full candidate; skipping costly six-task evaluation"
fi

if [[ "$DELETE_CHECKPOINT" == 1 ]]; then
  python - "$MODEL_DIR" "$RESULT_ROOT/checkpoint_cleanup.json" "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import shutil
import sys

target = Path(sys.argv[1]).resolve()
output = Path(sys.argv[2])
root = Path(sys.argv[3]).resolve()
if target != (root / "model").resolve():
    raise SystemExit(f"refusing unexpected cleanup target: {target}")
if not (target / "config.json").is_file() or not list(target.glob("*.safetensors")):
    raise SystemExit("refusing cleanup of incomplete DPRQ candidate checkpoint")
removed_bytes = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
shutil.rmtree(target)
payload = {
    "removed_path": str(target),
    "removed_bytes": removed_bytes,
    "recoverable": False,
    "reason": "explicit post-evaluation checkpoint cleanup request",
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY
fi

python - "$RESULT_ROOT" "$PPL_GATE_STATUS" "$SIX_TASKS_COMPLETED" <<'PY'
import json
from pathlib import Path
import shutil
import sys
import time

root = Path(sys.argv[1]).resolve()
gate_status = int(sys.argv[2])
six_tasks_completed = bool(int(sys.argv[3]))
removed = []
for name in ("tmp", "accelerate_offload"):
    target = (root / name).resolve()
    if target.parent != root:
        raise SystemExit(f"refusing unexpected temporary path: {target}")
    if target.exists():
        size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
        shutil.rmtree(target)
        removed.append({"path": str(target), "removed_bytes": size})
(root / "temp_cleanup.json").write_text(
    json.dumps({"removed": removed, "recoverable": False}, indent=2) + "\n",
    encoding="utf-8",
)
protocol_path = root / "run_protocol.json"
protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
protocol.update(
    {
        "ppl_sanity_gate": json.loads((root / "ppl_sanity_gate.json").read_text()),
        "six_tasks_completed": six_tasks_completed,
        "checkpoint_retained": (root / "model").exists(),
        "completed_at_unix": time.time(),
        "completed": True,
        "status": "completed" if gate_status == 0 else "candidate_retained_for_block_screening_after_full_model_rejection",
    }
)
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
