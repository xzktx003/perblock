#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 MODEL_SIZE PHYSICAL_GPU_ID" >&2
  echo "MODEL_SIZE is one of: 4b, 8b, 32b" >&2
  exit 2
fi

MODEL_SIZE=$1
GPU_ID=$2
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress.c4s6Zb
ENV_PYTHON=/tmp/perblock_lightcompress_env_86f564d/bin/python
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
POSITION_PATCH="$SCRIPT_DIR/patches/lightcompress_tesseraq_qwen3_position_embeddings.patch"

case "$MODEL_SIZE" in
  4b)
    SOURCE_MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
    MODEL_TAG=qwen3_4b
    EVAL_BATCH=8
    ;;
  8b)
    SOURCE_MODEL=/data01/datasets/Qwen3-8B
    MODEL_TAG=qwen3_8b
    EVAL_BATCH=4
    ;;
  32b)
    SOURCE_MODEL=/data01/datasets/Qwen3-32B
    MODEL_TAG=qwen3_32b
    EVAL_BATCH=1
    ;;
  *)
    echo "unsupported MODEL_SIZE: $MODEL_SIZE" >&2
    exit 2
    ;;
esac

CONFIG="$SCRIPT_DIR/lightcompress_tesseraq_qwen3_${MODEL_SIZE}_w3_official.yml"
RUN_NAME="lightcompress_tesseraq_qwen3_${MODEL_SIZE}_w3_native_pack_20260829"
RESULT_ROOT="$SCRIPT_DIR/results/$RUN_NAME"
CHECKPOINT_ROOT="/var/tmp/perblock_lightcompress_checkpoints/$RUN_NAME"
FAKE_MODEL="$CHECKPOINT_ROOT/fake_quant_model"
PACKED_MODEL="$RESULT_ROOT/model"

if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite existing result/checkpoint directory" >&2
  exit 1
fi
for required in \
  "$EXTERNAL_ROOT/llmc/__main__.py" \
  "$ENV_PYTHON" \
  "$CONFIG" \
  "$POSITION_PATCH" \
  "$SOURCE_MODEL/config.json"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done
if ! grep -q "quant_out = block(x, \*\*block_kwargs)" \
  "$EXTERNAL_ROOT/llmc/compression/quantization/tesseraq.py"; then
  git -C "$EXTERNAL_ROOT" apply "$POSITION_PATCH"
fi

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python "$REPO_ROOT/code/research_propagation/model_identity.py" \
  --model "$SOURCE_MODEL" --model-tag "$MODEL_TAG" \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

python - "$RESULT_ROOT/run_protocol.json" "$SOURCE_MODEL" "$FAKE_MODEL" "$PACKED_MODEL" "$GPU_ID" <<'PY'
import json
import sys
from pathlib import Path

output, source, fake, packed, gpu = sys.argv[1:]
payload = {
    "purpose": "reproduce TesseraQ and evaluate its code-preserving native W3 deployment projection",
    "source_model": source,
    "intermediate_fake_checkpoint": fake,
    "output_checkpoint": packed,
    "method": "LightCompress TesseraQ plus fixed-code least-squares deployment projection",
    "format": "native AutoRound asymmetric integer W3A16 group128",
    "calibration": {"dataset": "C4", "samples": 256, "seqlen": 2048},
    "optimization": {"threshold_stages": 10, "iterations_per_stage": 250},
    "projection": {"calibration_tokens": 0, "optimization_updates": 0},
    "physical_gpu": gpu,
    "ppl": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048},
    "tasks": ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"],
    "cleanup_policy": "delete the intermediate fake checkpoint only after packed evaluation and bit audit succeed",
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

"$ENV_PYTHON" "$SCRIPT_DIR/run_lightcompress_baseline.py" \
  --external-root "$EXTERNAL_ROOT" \
  --config "$CONFIG" \
  --output-dir "$RESULT_ROOT" \
  --checkpoint-dir "$CHECKPOINT_ROOT" \
  --expected-commit "$EXPECTED_COMMIT" \
  2>&1 | tee "$RESULT_ROOT/runner.log"

if [[ ! -f "$FAKE_MODEL/config.json" ]] || \
  [[ ! -f "$FAKE_MODEL/model.safetensors" && ! -f "$FAKE_MODEL/model.safetensors.index.json" ]]; then
  echo "TesseraQ fake checkpoint is missing a config or safetensors archive" >&2
  exit 1
fi

python "$REPO_ROOT/code/research_propagation/pack_tesseraq_asym.py" \
  --fake-checkpoint "$FAKE_MODEL" \
  --output-dir "$PACKED_MODEL" \
  --bits 3 --group-size 128 --scale-mode least_squares \
  --packing-device cuda:0 --dtype bfloat16 --max-shard-size 2GB \
  2>&1 | tee "$RESULT_ROOT/pack.log"

python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$PACKED_MODEL" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$PACKED_MODEL" --model-key "qwen3_${MODEL_SIZE}_w3_tesseraq_native_pack" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size "$EVAL_BATCH" 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method TesseraQ-NativePack-LSQ-W3A16-G128-asymmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --packed-model "$PACKED_MODEL" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT/six_tasks_full.json" "$RESULT_ROOT/effective_bitwidth.json" <<'PY'
import json
import sys
from pathlib import Path

tasks_path, bits_path = map(Path, sys.argv[1:])
tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
if not tasks.get("complete", False) or int(tasks.get("completed_tasks", 0)) != 6:
    raise SystemExit("six-task evaluation did not complete")
bits = json.loads(bits_path.read_text(encoding="utf-8"))
algorithmic = float(bits["algorithmic"]["effective_average_bits"])
packed = float(bits["packed_checkpoint"]["effective_average_bits"])
if abs(algorithmic - packed) > 1e-12:
    raise SystemExit(f"packed payload bit audit mismatch: algorithmic={algorithmic}, packed={packed}")
print(json.dumps({"six_tasks_complete": True, "effective_average_bits": packed}, indent=2))
PY

case "$CHECKPOINT_ROOT" in
  /var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_*_w3_native_pack_20260829) ;;
  *)
    echo "refusing unsafe checkpoint cleanup target: $CHECKPOINT_ROOT" >&2
    exit 1
    ;;
esac
FAKE_BYTES=$(du -sb "$CHECKPOINT_ROOT" | awk '{print $1}')
rm -rf -- "$CHECKPOINT_ROOT"
python - "$RESULT_ROOT/intermediate_checkpoint_cleanup.json" "$CHECKPOINT_ROOT" "$FAKE_BYTES" <<'PY'
import json
import sys
from pathlib import Path

output, removed, size = sys.argv[1:]
Path(output).write_text(
    json.dumps(
        {
            "removed_path": removed,
            "removed_bytes": int(size),
            "recoverable": False,
            "reason": "native packed checkpoint and all formal evaluations completed",
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
PY

echo "completed: $RESULT_ROOT"
