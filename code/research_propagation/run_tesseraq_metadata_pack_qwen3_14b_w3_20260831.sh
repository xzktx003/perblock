#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
SOURCE_MODEL=/data01/datasets/Qwen3-14B
FAKE_ROOT=/var/tmp/perblock_lightcompress_checkpoints/tesseraq_qwen3_14b_w3_official_retry3_20260829
FAKE_CHECKPOINT="$FAKE_ROOT/fake_quant_model"
LSQ_RESULT="$SCRIPT_DIR/results/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829"
LSQ_MODEL="$LSQ_RESULT/model"
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_14b_w3_tesseraq_native_pack_metadata_20260831"
TEMP_ROOT=/var/tmp/perblock_tesseraq_metadata_ablation_qwen3_14b_20260831
MODEL_DIR="$TEMP_ROOT/model"
START_UNIX=$(date +%s)

if [[ -e "$RESULT_ROOT" || -e "$TEMP_ROOT" ]]; then
  echo "refusing to overwrite an existing result or temporary directory" >&2
  exit 1
fi
for required in \
  "$SOURCE_MODEL/config.json" \
  "$FAKE_CHECKPOINT/config.json" \
  "$FAKE_CHECKPOINT/model.safetensors" \
  "$LSQ_MODEL/config.json" \
  "$LSQ_RESULT/wikitext2_ppl_full.json" \
  "$LSQ_RESULT/six_tasks_full.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing paired-ablation prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT" "$TEMP_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python "$SCRIPT_DIR/model_identity.py" \
  --model "$FAKE_CHECKPOINT" --model-tag qwen3_14b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

python - "$RESULT_ROOT/run_protocol.json" "$GPU_ID" "$FAKE_CHECKPOINT" "$LSQ_MODEL" "$MODEL_DIR" <<'PY'
import json
import sys
from pathlib import Path

output, gpu, fake, lsq, direct = sys.argv[1:]
payload = {
    "purpose": "paired causal ablation of direct metadata deployment versus fixed-code least-squares projection",
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "source_fake_checkpoint": fake,
    "reference_lsq_checkpoint": lsq,
    "temporary_direct_checkpoint": direct,
    "controlled_variables": [
        "model",
        "W3 code assignment",
        "group zero points",
        "group size",
        "packed runtime format",
        "PPL and six-task evaluation protocol",
    ],
    "treatment": "replace serialized metadata scales by the exact fixed-code least-squares minimizer rounded to FP16",
    "calibration_tokens": 0,
    "optimization_updates": 0,
    "trainable_parameters": 0,
    "ppl": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048},
    "tasks": ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"],
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/pack_tesseraq_asym.py" \
  --fake-checkpoint "$FAKE_CHECKPOINT" \
  --output-dir "$MODEL_DIR" \
  --bits 3 --group-size 128 --scale-mode metadata \
  --packing-device cuda:0 --dtype bfloat16 --max-shard-size 2GB \
  2>&1 | tee "$RESULT_ROOT/pack.log"

cp "$MODEL_DIR/packing_provenance.json" "$RESULT_ROOT/packing_provenance.json"

python - "$MODEL_DIR" "$LSQ_MODEL" "$RESULT_ROOT/code_invariance.json" <<'PY'
import json
import sys
from pathlib import Path

import torch

from research_propagation.pack_tesseraq_asym import SafetensorArchive

direct_path, lsq_path, output_path = map(Path, sys.argv[1:])
with SafetensorArchive(direct_path) as direct, SafetensorArchive(lsq_path) as lsq:
    direct_keys = direct.keys()
    lsq_keys = lsq.keys()
    code_keys = sorted(
        key for key in direct_keys if key.endswith((".qweight", ".qzeros"))
    )
    if set(code_keys) != {
        key for key in lsq_keys if key.endswith((".qweight", ".qzeros"))
    }:
        raise SystemExit("direct and projected checkpoints expose different code tensors")
    code_elements = 0
    for key in code_keys:
        left = direct.get_tensor(key)
        right = lsq.get_tensor(key)
        code_elements += left.numel()
        if not torch.equal(left, right):
            raise SystemExit(f"fixed-code invariant failed: {key}")

    scale_keys = sorted(key for key in direct_keys if key.endswith(".scales"))
    if set(scale_keys) != {key for key in lsq_keys if key.endswith(".scales")}:
        raise SystemExit("direct and projected checkpoints expose different scale tensors")
    scale_elements = 0
    changed_scale_elements = 0
    max_scale_abs_delta = 0.0
    for key in scale_keys:
        left = direct.get_tensor(key).float()
        right = lsq.get_tensor(key).float()
        difference = (left - right).abs()
        scale_elements += difference.numel()
        changed_scale_elements += int(torch.count_nonzero(difference))
        max_scale_abs_delta = max(max_scale_abs_delta, float(difference.max()))

payload = {
    "passed": True,
    "code_tensor_count": len(code_keys),
    "code_tensor_elements": code_elements,
    "all_qweight_and_qzeros_equal": True,
    "scale_tensor_count": len(scale_keys),
    "scale_elements": scale_elements,
    "changed_scale_elements": changed_scale_elements,
    "max_scale_abs_delta": max_scale_abs_delta,
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key qwen3_14b_w3_tesseraq_native_pack_metadata \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 4 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method TesseraQ-NativePack-Metadata-W3A16-G128-asymmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - \
  "$RESULT_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/six_tasks_full.json" \
  "$RESULT_ROOT/effective_bitwidth.json" \
  "$RESULT_ROOT/packing_provenance.json" \
  "$LSQ_RESULT/wikitext2_ppl_full.json" \
  "$LSQ_RESULT/six_tasks_full.json" \
  "$LSQ_MODEL/packing_provenance.json" \
  "$RESULT_ROOT/paired_projection_ablation.json" <<'PY'
import json
import math
import sys
from pathlib import Path

(
    direct_ppl_path,
    direct_tasks_path,
    bits_path,
    direct_pack_path,
    lsq_ppl_path,
    lsq_tasks_path,
    lsq_pack_path,
    output_path,
) = map(Path, sys.argv[1:])

def task_macro(path: Path) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not payload.get("complete") or int(payload.get("completed_tasks", 0)) != 6:
        raise SystemExit(f"six-task evaluation is incomplete: {path}")
    return float(payload["macro_average_accuracy"])

direct_ppl = float(json.loads(direct_ppl_path.read_text(encoding="utf-8"))["perplexity"])
lsq_ppl = float(json.loads(lsq_ppl_path.read_text(encoding="utf-8"))["perplexity"])
if not math.isfinite(direct_ppl) or not math.isfinite(lsq_ppl):
    raise SystemExit("non-finite paired PPL")
direct_macro = task_macro(direct_tasks_path)
lsq_macro = task_macro(lsq_tasks_path)
bits = json.loads(bits_path.read_text(encoding="utf-8"))
algorithmic_bits = float(bits["algorithmic"]["effective_average_bits"])
packed_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
if abs(algorithmic_bits - packed_bits) > 1e-12:
    raise SystemExit("native packed payload does not match the algorithmic bit audit")
direct_pack = json.loads(direct_pack_path.read_text(encoding="utf-8"))
lsq_pack = json.loads(lsq_pack_path.read_text(encoding="utf-8"))
if direct_pack["total_codes"] != lsq_pack["total_codes"]:
    raise SystemExit("paired checkpoints have different code counts")
payload = {
    "passed": True,
    "controlled_invariant": "all packed qweight and qzeros tensors are exactly equal",
    "direct_metadata": {
        "ppl": direct_ppl,
        "six_task_macro": direct_macro,
        "deployed_qdq_sse": float(direct_pack["deployed_qdq_sse"]),
        "effective_average_bits": packed_bits,
    },
    "fixed_code_lsq_projection": {
        "ppl": lsq_ppl,
        "six_task_macro": lsq_macro,
        "deployed_qdq_sse": float(lsq_pack["deployed_qdq_sse"]),
        "effective_average_bits": packed_bits,
    },
    "projection_effect": {
        "sse_reduction_percent": 100.0 * (
            1.0 - float(lsq_pack["deployed_qdq_sse"]) / float(direct_pack["deployed_qdq_sse"])
        ),
        "ppl_reduction_percent": 100.0 * (1.0 - lsq_ppl / direct_ppl),
        "macro_change_percentage_points": 100.0 * (lsq_macro - direct_macro),
    },
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

python - "$TEMP_ROOT" "$FAKE_ROOT" "$RESULT_ROOT/checkpoint_cleanup.json" <<'PY'
import json
from pathlib import Path
import shutil
import sys

temp_root, fake_root, output_path = map(Path, sys.argv[1:])
expected_temp = Path("/var/tmp/perblock_tesseraq_metadata_ablation_qwen3_14b_20260831")
expected_fake = Path("/var/tmp/perblock_lightcompress_checkpoints/tesseraq_qwen3_14b_w3_official_retry3_20260829")
if temp_root != expected_temp or fake_root != expected_fake:
    raise SystemExit("refusing unexpected cleanup targets")
for target in (temp_root, fake_root):
    if not target.is_dir() or target.is_symlink():
        raise SystemExit(f"refusing unexpected cleanup target: {target}")

def payload_bytes(root: Path) -> int:
    return sum(entry.stat().st_size for entry in root.rglob("*") if entry.is_file())

direct_bytes = payload_bytes(temp_root)
fake_bytes = payload_bytes(fake_root)
shutil.rmtree(temp_root)
shutil.rmtree(fake_root)
payload = {
    "removed": [
        {"path": str(temp_root), "bytes": direct_bytes, "kind": "paired direct-metadata packed checkpoint"},
        {"path": str(fake_root), "bytes": fake_bytes, "kind": "completed TesseraQ BF16 fake checkpoint"},
    ],
    "removed_bytes": direct_bytes + fake_bytes,
    "recoverable": False,
    "reason": "paired PPL, six-task, fixed-code, and effective-bit gates all passed",
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

END_UNIX=$(date +%s)
python - "$RESULT_ROOT/run_protocol.json" "$RESULT_ROOT/paired_projection_ablation.json" "$RESULT_ROOT/checkpoint_cleanup.json" "$START_UNIX" "$END_UNIX" <<'PY'
import json
import sys
from pathlib import Path

protocol_path, result_path, cleanup_path = map(Path, sys.argv[1:4])
start, end = map(int, sys.argv[4:])
protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
protocol["paired_result"] = json.loads(result_path.read_text(encoding="utf-8"))
protocol["checkpoint_cleanup"] = json.loads(cleanup_path.read_text(encoding="utf-8"))
protocol["start_time_unix"] = start
protocol["end_time_unix"] = end
protocol["elapsed_seconds"] = end - start
protocol["completed"] = True
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
