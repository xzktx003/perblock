#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ! "$1" =~ ^[0-7]$ ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID_0_TO_7 [RUN_STAMP]" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
MODEL=/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011
STAMP=${2:-$(date +%Y%m%d-%H%M%S)}
RUN_TAG="qwen35_9b_gptqmodel_w3g128_evalscope_${STAMP}"
RESULT_ROOT="$SCRIPT_DIR/results/$RUN_TAG"
MODEL_DIR="$RESULT_ROOT/model"
CALIBRATION="$RESULT_ROOT/pile_128x2048_s42.jsonl"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
CONDA_ROOT=/data01/home/zukang.xu/anaconda3

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite $RESULT_ROOT" >&2
  exit 1
fi
for required in "$MODEL/config.json" "$C4_ARROW" "$SCRIPT_DIR/run_evalscope_qwen35.py"; do
  [[ -e "$required" ]] || { echo "missing prerequisite: $required" >&2; exit 1; }
done
mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data01/home/zukang.xu/.cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
set +u
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate xh2
set -u

python "$REPO_ROOT/code/research_propagation/export_autoround_calibration.py" \
  --model "$MODEL" --output "$CALIBRATION" --dataset NeelNanda/pile-10k \
  --seqlen 2048 --nsamples 128 --seed 42 2>&1 | tee "$RESULT_ROOT/calibration.log"

python "$REPO_ROOT/code/research_propagation/quantize_gptqmodel_v7_baseline.py" \
  --model "$MODEL" --calibration "$CALIBRATION" --output-dir "$MODEL_DIR" \
  --bits 3 --group-size 128 --batch-size 2 --device cuda:0 \
  --offload-dir "$RESULT_ROOT/gptq_offload" --seed 42 --trust-remote-code \
  --qwen35-mixed-attention 2>&1 | tee "$RESULT_ROOT/quantize.log"

PPL_COMPLETE=true
if ! python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  --loader gptqmodel --gptq-backend torch --gptq-qwen35-compat \
  2>&1 | tee "$RESULT_ROOT/wikitext2_ppl.log"; then
  PPL_COMPLETE=false
  echo "WikiText-2 PPL failed; continuing to accuracy evaluations." | tee -a "$RESULT_ROOT/ppl_status.log"
fi
if ! python "$REPO_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL_DIR" --output "$RESULT_ROOT/c4_ppl_128x2048.json" \
  --dataset c4 --split validation --c4-arrow "$C4_ARROW" --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 --loader gptqmodel \
  --gptq-backend torch --gptq-qwen35-compat \
  2>&1 | tee "$RESULT_ROOT/c4_ppl.log"; then
  PPL_COMPLETE=false
  echo "C4 PPL failed; continuing to accuracy evaluations." | tee -a "$RESULT_ROOT/ppl_status.log"
fi

python "$SCRIPT_DIR/audit_effective_bitwidth.py" \
  --reference-model "$MODEL" --method GPTQModel-v7-Qwen3.5-9B-W3A16-G128 \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python "$SCRIPT_DIR/run_evalscope_qwen35.py" \
  --model "$MODEL_DIR" --model-id "$RUN_TAG" --output-dir "$RESULT_ROOT/evalscope_safe" \
  --datasets arc piqa math_500 gpqa_diamond --arc-subsets ARC-Challenge ARC-Easy \
  --max-tokens 2048 --eval-batch-size 1 2>&1 | tee "$RESULT_ROOT/evalscope.log"

python "$REPO_ROOT/code/research_propagation/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" --model-key "$RUN_TAG" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 \
  --dtype bfloat16 --batch-size 1 --loader gptqmodel --gptq-backend torch \
  --trust-remote-code 2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/run_manifest.json" "$MODEL" "$MODEL_DIR" "$GPU_ID" "$PPL_COMPLETE" <<'PY'
import json
import sys
import time
from pathlib import Path

output, source, model, gpu, ppl_complete = sys.argv[1:]
payload = {
    "model": source,
    "checkpoint": model,
    "method": "GPTQModel-v7 W3A16/G128",
    "calibration": "NeelNanda/pile-10k; 128 samples x 2048 tokens; seed 42",
    "evaluation": "EvalScope 1.4.1; ARC-C/E, PIQA, MATH-500, GPQA-Diamond; plus six lm_eval tasks",
    "effective_bitwidth_file": str(Path(output).with_name("effective_bitwidth.json")),
    "ppl_complete": ppl_complete == "true",
    "physical_gpu": int(gpu),
    "completed": True,
    "completed_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
