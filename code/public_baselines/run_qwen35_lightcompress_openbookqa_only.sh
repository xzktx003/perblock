#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ! "$2" =~ ^[0-7]$ || ! "$3" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "usage: $0 {tesseraq|omniquant} PHYSICAL_GPU_ID RUN_SUFFIX" >&2
  exit 2
fi

METHOD=${1,,}
GPU_ID=$2
RUN_SUFFIX=$3
case "$METHOD" in
  tesseraq) METHOD_NAME=TesseraQ; ZERO_BITS=3; CONFIG_NAME=lightcompress_tesseraq_qwen35_9b_w3g128_20261011.yml ;;
  omniquant) METHOD_NAME=OmniQuant; ZERO_BITS=3; CONFIG_NAME=lightcompress_omniquant_qwen35_9b_w3g128_20261011.yml ;;
  *) echo "unsupported method: $METHOD" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress_qwen35_20261011
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
MODEL_PATH=/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011
CONFIG="$SCRIPT_DIR/$CONFIG_NAME"
RUN_TAG="qwen35_9b_${METHOD}_w3g128_obqa_${RUN_SUFFIX}"
RESULT_ROOT="$SCRIPT_DIR/results/$RUN_TAG"
CHECKPOINT_ROOT="/var/tmp/perblock_lightcompress_checkpoints/$RUN_TAG"
MODEL_DIR="$CHECKPOINT_ROOT/fake_quant_model"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
LIGHTCOMPRESS_RUNNER="$SCRIPT_DIR/run_lightcompress_baseline_qwen35_20261011.py"
BITWIDTH_AUDIT="$SCRIPT_DIR/audit_effective_bitwidth_qwen35_20261011.py"

for required in \
  "$EXTERNAL_ROOT/llmc/__main__.py" \
  "$CONFIG" \
  "$MODEL_PATH/config.json" \
  "$C4_ARROW" \
  "$SCRIPT_DIR/qwen35_lightcompress_entrypoint.py" \
  "$LIGHTCOMPRESS_RUNNER" \
  "$BITWIDTH_AUDIT" \
  "$SCRIPT_DIR/run_evalscope_qwen35.py" \
  "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py"; do
  [[ -e "$required" ]] || { echo "missing prerequisite: $required" >&2; exit 1; }
done
[[ ! -e "$RESULT_ROOT" && ! -e "$CHECKPOINT_ROOT" ]] || {
  echo "refusing to overwrite result/checkpoint path" >&2
  exit 1
}
[[ "$(git -C "$EXTERNAL_ROOT" rev-parse HEAD)" == "$EXPECTED_COMMIT" ]] || {
  echo "LightCompress commit mismatch" >&2
  exit 1
}

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data01/home/zukang.xu/.cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT/code:$EXTERNAL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
set +u
source /data01/home/zukang.xu/anaconda3/etc/profile.d/conda.sh
conda activate xh2
set -u
mkdir -p "$RESULT_ROOT"

python "$LIGHTCOMPRESS_RUNNER" \
  --external-root "$EXTERNAL_ROOT" \
  --config "$CONFIG" \
  --output-dir "$RESULT_ROOT" \
  --checkpoint-dir "$CHECKPOINT_ROOT" \
  --entrypoint-script "$SCRIPT_DIR/qwen35_lightcompress_entrypoint.py" \
  --expected-commit "$EXPECTED_COMMIT" \
  2>&1 | tee "$RESULT_ROOT/runner.log"

[[ -s "$MODEL_DIR/config.json" ]] || {
  echo "saved fake-quant checkpoint not found: $MODEL_DIR" >&2
  exit 1
}

python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"
python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/c4_ppl_full.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"
python "$BITWIDTH_AUDIT" \
  --reference-model "$MODEL_PATH" \
  --method "LightCompress-${METHOD_NAME}-Qwen3.5-9B-W3A16-G128" \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits "$ZERO_BITS" --residual-bits 16 \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"
python "$SCRIPT_DIR/run_evalscope_qwen35.py" \
  --model "$MODEL_DIR" --model-id "lightcompress_${METHOD}_qwen35_9b_w3g128_${RUN_SUFFIX}" \
  --output-dir "$RESULT_ROOT/openbookqa_evalscope" \
  --datasets openbookqa --max-tokens 2048 --eval-batch-size 8 \
  --dataset-hub huggingface \
  2>&1 | tee "$RESULT_ROOT/openbookqa_evalscope.log"
python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key "$RUN_TAG" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 \
  --dtype bfloat16 --batch-size 8 --trust-remote-code \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/run_manifest.json" "$RESULT_ROOT" "$MODEL_DIR" "$METHOD_NAME" "$GPU_ID" <<'PY'
import json
import sys
import time
from pathlib import Path

manifest, result_root, checkpoint, method, gpu = sys.argv[1:]
root = Path(result_root)
wiki = json.loads((root / "wikitext2_ppl_full.json").read_text(encoding="utf-8"))
c4 = json.loads((root / "c4_ppl_full.json").read_text(encoding="utf-8"))
openbook = json.loads((root / "openbookqa_evalscope/evalscope_config.json").read_text(encoding="utf-8"))
six = json.loads((root / "six_tasks_full.json").read_text(encoding="utf-8"))
if wiki.get("seqlen") != 2048 or c4.get("seqlen") != 2048:
    raise SystemExit("PPL output does not match the required 2048-token sequence length")
if openbook.get("datasets") != ["openbookqa"] or openbook.get("generation_config", {}).get("max_tokens") != 2048:
    raise SystemExit("OpenBookQA output configuration mismatch")
if not six.get("complete") or six.get("completed_tasks") != 6:
    raise SystemExit("six-task accuracy evaluation is incomplete; retaining temporary checkpoint")
payload = {
    "model": "/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011",
    "method": f"LightCompress {method} Qwen3.5-9B W3A16/G128",
    "checkpoint": checkpoint,
    "quantization_config": "pinned repository YAML; seed 42; PileVal 128 x 2048",
    "evaluations": {
        "ppl": ["WikiText-2 test, seqlen=2048", "C4 validation, 128 x 2048"],
        "evalscope": "OpenBookQA test, max_tokens=2048, batch=8",
        "lm_eval": ["ARC-C", "ARC-E", "HellaSwag", "LAMBADA", "PIQA", "WinoGrande"],
    },
    "required_outputs_present": (root / "effective_bitwidth.json").is_file(),
    "physical_gpu": int(gpu),
    "checkpoint_retained_after_evaluation": False,
    "completed_at_unix": time.time(),
}
if not payload["required_outputs_present"]:
    raise SystemExit("required output missing; retaining temporary checkpoint")
Path(manifest).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

if [[ -L "$CHECKPOINT_ROOT" || "$CHECKPOINT_ROOT" != "/var/tmp/perblock_lightcompress_checkpoints/$RUN_TAG" ]]; then
  echo "refusing unexpected checkpoint cleanup target: $CHECKPOINT_ROOT" >&2
  exit 1
fi
rm -rf -- "$CHECKPOINT_ROOT"
echo "completed: $RESULT_ROOT"
