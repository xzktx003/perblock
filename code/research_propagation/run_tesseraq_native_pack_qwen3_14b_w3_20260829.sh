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
FAKE_CHECKPOINT=/var/tmp/perblock_lightcompress_checkpoints/tesseraq_qwen3_14b_w3_official_retry3_20260829/fake_quant_model
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829"
MODEL_DIR="$RESULT_ROOT/model"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi
for required in \
  "$SOURCE_MODEL/config.json" \
  "$FAKE_CHECKPOINT/config.json" \
  "$FAKE_CHECKPOINT/model.safetensors"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT/code"

python "$SCRIPT_DIR/model_identity.py" \
  --model "$FAKE_CHECKPOINT" --model-tag qwen3_14b \
  --output "$RESULT_ROOT/model_identity.json" --require-size-tag \
  2>&1 | tee "$RESULT_ROOT/model_identity.log"

python - "$RESULT_ROOT/run_protocol.json" "$SOURCE_MODEL" "$FAKE_CHECKPOINT" "$MODEL_DIR" "$GPU_ID" <<'PY'
import json
import sys
from pathlib import Path

output, source, fake, model, gpu = sys.argv[1:]
payload = {
    "purpose": "deployment-project TesseraQ fake W3 into a reloadable native packed checkpoint",
    "source_model": source,
    "source_fake_checkpoint": fake,
    "output_checkpoint": model,
    "format": "native AutoRound asymmetric integer W3A16 group128",
    "code_policy": "recover TesseraQ codes once and freeze them",
    "scale_policy": "closed-form least-squares projection followed by FP16 storage",
    "calibration_tokens": 0,
    "optimization_updates": 0,
    "trainable_parameters": 0,
    "physical_gpu": gpu,
    "ppl": {"dataset": "wikitext-2-raw-v1:test", "seqlen": 2048},
    "tasks": ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"],
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/pack_tesseraq_asym.py" \
  --fake-checkpoint "$FAKE_CHECKPOINT" \
  --output-dir "$MODEL_DIR" \
  --bits 3 --group-size 128 --scale-mode least_squares \
  --packing-device cuda:0 --dtype bfloat16 --max-shard-size 2GB \
  2>&1 | tee "$RESULT_ROOT/pack.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key qwen3_14b_w3_tesseraq_native_pack_lsq \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 4 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method TesseraQ-NativePack-LSQ-W3A16-G128-asymmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - \
  "$RESULT_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/six_tasks_full.json" \
  "$RESULT_ROOT/deployment_projection_comparison.json" <<'PY'
import json
import sys
from pathlib import Path

ppl_path, tasks_path, output_path = map(Path, sys.argv[1:])
ppl = float(json.loads(ppl_path.read_text(encoding="utf-8"))["perplexity"])
tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
task_names = ["arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"]
if "task_metrics" in tasks:
    values = [float(tasks["task_metrics"][name]["primary_score"]) for name in task_names]
else:
    results = tasks.get("results", tasks)
    values = []
    for name in task_names:
        result = results[name]
        value = result.get("acc_norm,none", result.get("acc,none"))
        values.append(float(value))
macro = sum(values) / len(values)
fake_ppl = 9.564250751998507
fake_macro = 0.7254232139481256
payload = {
    "fake_tesseraq": {"ppl": fake_ppl, "six_task_macro": fake_macro},
    "native_packed_lsq": {"ppl": ppl, "six_task_macro": macro},
    "delta": {
        "ppl_relative_percent": 100.0 * (ppl / fake_ppl - 1.0),
        "six_task_percentage_points": 100.0 * (macro - fake_macro),
    },
    "gate": {
        "max_ppl_regression_percent": 0.25,
        "max_macro_regression_percentage_points": 0.10,
    },
}
payload["gate_passed"] = (
    payload["delta"]["ppl_relative_percent"] <= payload["gate"]["max_ppl_regression_percent"]
    and payload["delta"]["six_task_percentage_points"] >= -payload["gate"]["max_macro_regression_percentage_points"]
)
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
if not payload["gate_passed"]:
    raise SystemExit("deployment projection exceeded the declared fidelity gate")
PY

echo "completed: $RESULT_ROOT"
