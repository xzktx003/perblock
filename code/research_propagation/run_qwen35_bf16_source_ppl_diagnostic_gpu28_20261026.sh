#!/usr/bin/env bash
set -Eeuo pipefail

GPU_ID=${GPU_ID:-7}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
MODEL=/data01/home/zukang.xu/.cache/huggingface/perblock_models/qwen35_9b_20261011
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/qwen35_bf16_source_ppl_diagnostic_gpu${GPU_ID}_20261026-1719"

if [[ ! -f "$MODEL/config.json" || ! -f "$C4_ARROW" ]]; then
  echo "missing Qwen3.5 source model or pinned C4 validation Arrow file" >&2
  exit 1
fi
if [[ ! -f "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" ]]; then
  echo "evaluate_ppl.py not found in project" >&2
  exit 1
fi
if [[ -e "$RUN_DIR" ]]; then
  echo "refusing to overwrite diagnostic output: $RUN_DIR" >&2
  exit 1
fi

FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d '[:space:]')
if [[ ! "$FREE_MIB" =~ ^[0-9]+$ ]] || (( FREE_MIB < 28000 )); then
  echo "GPU ${GPU_ID} has only ${FREE_MIB:-unknown} MiB free; need at least 28000 MiB" >&2
  exit 1
fi

mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data01/home/zukang.xu/.cache/huggingface
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

set +u
source /data01/home/zukang.xu/anaconda3/etc/profile.d/conda.sh
conda activate xh2
set -u

write_terminal_status() {
  local rc=$?
  if (( rc == 0 )); then
    touch "$RUN_DIR/COMPLETED.txt"
  else
    printf 'exit_code=%s\n' "$rc" > "$RUN_DIR/FAILED.txt"
  fi
}
trap write_terminal_status EXIT

python - "$RUN_DIR/run_manifest.json" "$MODEL" "$GPU_ID" "$FREE_MIB" <<'PY'
import json
import sys
from pathlib import Path

out, model, gpu, free_mib = sys.argv[1:]
Path(out).write_text(json.dumps({
    "experiment": "Qwen3.5-9B BF16 source PPL diagnostic",
    "model": model,
    "gpu_physical_id": int(gpu),
    "free_memory_mib_at_start": int(free_mib),
    "datasets": ["wikitext-2-raw-v1:test", "allenai/c4:validation"],
    "seqlen": 2048,
    "dtype": "bfloat16",
    "purpose": "Distinguish source-model evaluation protocol issues from the anomalous AWQ anchor PPL",
}, indent=2) + "\n", encoding="utf-8")
PY

python "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL" \
  --output "$RUN_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 \
  --device cuda:0 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RUN_DIR/wikitext2_ppl.log"

python "$PROJECT_ROOT/code/research_propagation/evaluate_ppl.py" \
  --model "$MODEL" \
  --output "$RUN_DIR/c4_ppl_full.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 --trust-remote-code \
  2>&1 | tee "$RUN_DIR/c4_ppl.log"
