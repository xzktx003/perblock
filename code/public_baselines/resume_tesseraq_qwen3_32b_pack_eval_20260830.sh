#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
SOURCE_MODEL=/data01/datasets/Qwen3-32B
RESULT_ROOT="$SCRIPT_DIR/results/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829"
CHECKPOINT_ROOT=/var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829
FAKE_MODEL="$CHECKPOINT_ROOT/fake_quant_model"
PACKED_MODEL="$RESULT_ROOT/model"
START_UNIX=$(date +%s)

for required in \
  "$SOURCE_MODEL/config.json" \
  "$RESULT_ROOT/run_manifest.json" \
  "$FAKE_MODEL/config.json" \
  "$FAKE_MODEL/model.safetensors.index.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing resume prerequisite: $required" >&2
    exit 1
  fi
done
if [[ -e "$PACKED_MODEL" ]]; then
  echo "refusing to overwrite packed model: $PACKED_MODEL" >&2
  exit 1
fi
python - "$RESULT_ROOT/run_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not manifest.get("completed") or manifest.get("return_code") != 0:
    raise SystemExit("TesseraQ training manifest is not successful")
PY

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python - "$RESULT_ROOT/resume_protocol.json" "$FAKE_MODEL" "$PACKED_MODEL" "$GPU_ID" <<'PY'
import json
import sys
from pathlib import Path

output, fake, packed, gpu = sys.argv[1:]
payload = {
    "purpose": "resume only deployment packing and formal evaluation after successful 32B training",
    "source_fake_checkpoint": fake,
    "output_checkpoint": packed,
    "training_repeated": False,
    "format_fix": "read Hugging Face sharded safetensors through model.safetensors.index.json",
    "physical_gpu": gpu,
    "ppl": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048},
    "tasks": ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"],
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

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
  --model "$PACKED_MODEL" --model-key qwen3_32b_w3_tesseraq_native_pack \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 1 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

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
  /var/tmp/perblock_lightcompress_checkpoints/lightcompress_tesseraq_qwen3_32b_w3_native_pack_20260829) ;;
  *)
    echo "refusing unsafe checkpoint cleanup target: $CHECKPOINT_ROOT" >&2
    exit 1
    ;;
esac
FAKE_BYTES=$(du -sb "$CHECKPOINT_ROOT" | awk '{print $1}')
rm -rf -- "$CHECKPOINT_ROOT"
END_UNIX=$(date +%s)
python - "$RESULT_ROOT/intermediate_checkpoint_cleanup.json" "$RESULT_ROOT/resume_manifest.json" "$CHECKPOINT_ROOT" "$FAKE_BYTES" "$START_UNIX" "$END_UNIX" <<'PY'
import json
import sys
from pathlib import Path

cleanup_path, manifest_path, removed, size, start, end = sys.argv[1:]
Path(cleanup_path).write_text(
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
Path(manifest_path).write_text(
    json.dumps(
        {
            "completed": True,
            "return_code": 0,
            "start_time_unix": int(start),
            "end_time_unix": int(end),
            "elapsed_seconds": int(end) - int(start),
            "training_repeated": False,
        },
        indent=2,
    ) + "\n",
    encoding="utf-8",
)
PY

echo "completed: $RESULT_ROOT"
