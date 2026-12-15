#!/usr/bin/env bash
set -euo pipefail

# Evaluate the completed Llama2-7B AutoRound W3A16/G128 checkpoint.
# Args: physical-gpu run-label
GPU=${1:?physical GPU index required}
LABEL=${2:?timestamped run label required}

RUNTIME_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/table_fill_runtime_20261021
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
OUT="$RESULT_ROOT/$LABEL"
MODEL="$RESULT_ROOT/llama2_7b_autoround_w3a16g128_20261021-1850"
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--NousResearch--Llama-2-7b-hf/snapshots/8efe6c9b93655b934e27bd9981e3ec13e55aee9d
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

for path in "$SOURCE/config.json" "$MODEL/model.safetensors.index.json" "$C4_ARROW"; do
  [[ -s "$path" ]] || { echo "missing AutoRound evaluation input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

"$PYTHON" -u code/research_propagation/evaluate_ppl.py \
  --model "$MODEL" --output "$OUT/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  > "$OUT/wikitext2_ppl.log" 2>&1
"$PYTHON" -u code/research_propagation/evaluate_ppl.py \
  --model "$MODEL" --output "$OUT/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16 \
  > "$OUT/c4_ppl.log" 2>&1
"$PYTHON" -u code/research_propagation/evaluate_llama8_tasks.py \
  --model "$MODEL" --model-key llama2_7b_autoround_w3a16g128 \
  --output "$OUT/eight_tasks_full.json" --device cuda:0 --batch-size 8 --dtype bfloat16 \
  > "$OUT/eight_tasks.log" 2>&1
"$PYTHON" -u "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE" --method AutoRound-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$MODEL" --output "$OUT/effective_bitwidth.json" \
  > "$OUT/effective_bitwidth.log" 2>&1

"$PYTHON" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
wiki = json.loads((out / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((out / "c4_ppl_128x2048.json").read_text())
tasks = json.loads((out / "eight_tasks_full.json").read_text())
bits = json.loads((out / "effective_bitwidth.json").read_text())
if tasks.get("complete") is not True or int(tasks.get("completed_tasks", 0)) != 8:
    raise SystemExit(f"incomplete task suite: {tasks.get('completed_tasks')}/8")
summary = {
    "model": "Llama-2-7B",
    "condition": "AutoRound W3A16/G128",
    "family_protocol": "llama8",
    "status": "complete",
    "wikitext2_ppl": wiki["perplexity"],
    "c4_ppl_128x2048": c4["perplexity"],
    "macro_average_accuracy": tasks["macro_average_accuracy"],
    "task_metrics": tasks["task_metrics"],
    "completed_tasks": 8,
    "algorithmic_average_bits": bits["algorithmic"]["effective_average_bits"],
    "effective_average_bits": bits["packed_checkpoint"]["effective_average_bits"],
}
(out / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))
PY

printf 'completed_at=%s\noutput=%s\n' "$(date --iso-8601=seconds)" "$OUT" > "$OUT/COMPLETED.txt"
