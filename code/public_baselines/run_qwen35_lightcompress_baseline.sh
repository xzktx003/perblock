#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 {awq|tesseraq|omniquant} PHYSICAL_GPU_ID" >&2
  exit 2
fi

METHOD=$1
GPU_ID=$2
RUN_SUFFIX=${RUN_SUFFIX:-}
if [[ -n "$RUN_SUFFIX" && ! "$RUN_SUFFIX" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "RUN_SUFFIX may contain only letters, digits, underscores, and hyphens" >&2
  exit 2
fi
case "$METHOD" in
  awq) METHOD_NAME=AWQ ; ZERO_BITS=0 ; CONFIG_NAME=lightcompress_awq_qwen35_9b_w3g128_20261011.yml ;;
  tesseraq) METHOD_NAME=TesseraQ ; ZERO_BITS=3 ; CONFIG_NAME=lightcompress_tesseraq_qwen35_9b_w3g128_20261011.yml ;;
  omniquant) METHOD_NAME=OmniQuant ; ZERO_BITS=3 ; CONFIG_NAME=lightcompress_omniquant_qwen35_9b_w3g128_20261011.yml ;;
  *) echo "unsupported method: $METHOD" >&2; exit 2 ;;
esac

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
EXTERNAL_ROOT=/tmp/perblock_lightcompress_qwen35_20261011
EXPECTED_COMMIT=86f564ddb1d6548b228c67a10509a4ed7264345c
MODEL_PATH=/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011
CONFIG="$SCRIPT_DIR/$CONFIG_NAME"
RUN_TAG="qwen35_9b_${METHOD,,}_w3g128_evalscope_20261011${RUN_SUFFIX:+_$RUN_SUFFIX}"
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
  "$BITWIDTH_AUDIT"; do
  if [[ ! -e "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done
if [[ -e "$RESULT_ROOT" || -e "$CHECKPOINT_ROOT" ]]; then
  echo "refusing to overwrite result/checkpoint path" >&2
  exit 1
fi
if [[ "$(git -C "$EXTERNAL_ROOT" rev-parse HEAD)" != "$EXPECTED_COMMIT" ]]; then
  echo "LightCompress commit mismatch" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data01/home/zukang.xu/.cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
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

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
  echo "saved fake-quant checkpoint not found: $MODEL_DIR" >&2
  exit 1
fi

python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"
python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/c4_ppl_full.json" \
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
  --model "$MODEL_DIR" \
  --model-id "lightcompress_${METHOD,,}_qwen35_9b_w3g128" \
  --output-dir "$RESULT_ROOT/evalscope_safe" \
  --datasets arc piqa math_500 gpqa_diamond \
  --arc-subsets ARC-Challenge ARC-Easy \
  --max-tokens 2048 --eval-batch-size 1 \
  2>&1 | tee "$RESULT_ROOT/evalscope.log"

# Optional required lm_eval suite for comprehensive Qwen3.5 reporting.
if [[ "${PERBLOCK_QWEN35_RUN_SIX_TASKS:-0}" == "1" ]]; then
  python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
    --model "$MODEL_DIR" --model-key "$RUN_TAG" \
    --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 \
    --dtype bfloat16 --batch-size 8 --trust-remote-code \
    2>&1 | tee "$RESULT_ROOT/six_tasks.log"
fi

python - "$RESULT_ROOT/checkpoint_provenance.json" "$MODEL_DIR" "$MODEL_PATH" "$METHOD_NAME" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
source_model = Path(sys.argv[3])
method = sys.argv[4]
payload = {
    "checkpoint_path": str(model_dir),
    "source_model": str(source_model),
    "checkpoint_kind": "temporary fake-dequantized Hugging Face checkpoint",
    "quantization": f"LightCompress {method} Qwen3.5-9B W3A16/G128",
    "model_safetensors_bytes": sum(p.stat().st_size for p in model_dir.glob("*.safetensors")),
    "all_requested_metrics_present": all(
    (output.parent / name).is_file()
        for name in ["wikitext2_ppl_full.json", "c4_ppl_full.json", "effective_bitwidth.json"]
    ),
    "evalscope_output_present": (output.parent / "evalscope_safe").is_dir(),
    "six_task_output_present": (output.parent / "six_tasks_full.json").is_file(),
    "checkpoint_retained_after_evaluation": False,
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

if [[ -L "$CHECKPOINT_ROOT" || "$CHECKPOINT_ROOT" != "/var/tmp/perblock_lightcompress_checkpoints/$RUN_TAG" ]]; then
  echo "refusing unexpected checkpoint cleanup target: $CHECKPOINT_ROOT" >&2
  exit 1
fi
rm -rf -- "$CHECKPOINT_ROOT"
echo "completed: $RESULT_ROOT"
