#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG PHYSICAL_GPU_ID" >&2
  exit 2
fi

MODEL=$1
MODEL_TAG=$2
GPU_ID=$3
RUN_STAMP=${PERBLOCK_RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_gptq_anchor_for_dprq_${RUN_STAMP}"
MODEL_DIR="$RESULT_ROOT/model"
CALIBRATION="$RESULT_ROOT/pile_128x2048_s42.jsonl"
OFFLOAD_DIR="$RESULT_ROOT/gptq_offload"

if [[ ! "$MODEL_TAG" =~ ^[a-z0-9_]+$ ]]; then
  echo "MODEL_TAG must contain only lowercase letters, digits, and underscores" >&2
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

mkdir -p "$RESULT_ROOT"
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
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
if not payload["passed"]:
    raise SystemExit("insufficient disk to regenerate the GPTQ certification anchor")
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$MODEL_TAG" "$GPU_ID" "$REPO_ROOT" <<'PY'
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

output, model, model_tag, gpu, repo_root = sys.argv[1:]
payload = {
    "purpose": "regenerate_exact_same_budget_gptq_anchor_for_dprq_certification",
    "model": model,
    "model_tag": model_tag,
    "quantization": "symmetric_integer_W3A16_group128",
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
        "batch_size": 1,
        "seed": 42,
    },
    "prior_formal_evaluation": (
        "code/research_propagation/results/"
        "llama3_70b_w3_gptqmodel_full_128x2048_20260901-013557"
    ),
    "regeneration_validation": {
        "dataset": "wikitext-2-raw-v1:validation",
        "sequence_length": 2048,
        "segments": 1,
        "loader": "gptqmodel",
        "backend": "torch",
    },
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "repo_commit_at_start": subprocess.check_output(
        ["git", "-C", repo_root, "rev-parse", "HEAD"], text=True
    ).strip(),
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/export_autoround_calibration.py" \
  --model "$MODEL" --output "$CALIBRATION" --dataset NeelNanda/pile-10k \
  --seqlen 2048 --nsamples 128 --seed 42 \
  2>&1 | tee "$RESULT_ROOT/calibration.log"

{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_gptqmodel_v7_baseline.py" \
    --model "$MODEL" --calibration "$CALIBRATION" --output-dir "$MODEL_DIR" \
    --bits 3 --group-size 128 --batch-size 1 --device cuda:0 \
    --offload-dir "$OFFLOAD_DIR" --seed 42
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

cp "$MODEL_DIR/gptqmodel_v7_metadata.json" "$RESULT_ROOT/gptqmodel_v7_metadata.json"
python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_validation_ppl_1x2048.json" \
  --seqlen 2048 --split validation --max-samples 1 --device cuda:0 --dtype bfloat16 \
  --loader gptqmodel --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/validation_ppl.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method GPTQModel-v7-anchor-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL_DIR" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
protocol_path = root / "run_protocol.json"
protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
ppl = json.loads((root / "wikitext2_validation_ppl_1x2048.json").read_text())
bits = json.loads((root / "effective_bitwidth.json").read_text())
packed = float(bits["packed_checkpoint"]["effective_average_bits"])
algorithmic = float(bits["algorithmic"]["effective_average_bits"])
if not (0 <= packed - algorithmic <= 0.1):
    raise SystemExit("regenerated GPTQ anchor has unexpected packed-bit overhead")
protocol.update(
    {
        "validation_ppl": float(ppl["perplexity"]),
        "algorithmic_average_bits": algorithmic,
        "packed_average_bits": packed,
        "checkpoint_retained_for_certification": True,
        "completed_at_unix": time.time(),
        "completed": True,
    }
)
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
