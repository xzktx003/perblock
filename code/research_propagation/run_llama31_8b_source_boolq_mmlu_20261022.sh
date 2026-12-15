#!/usr/bin/env bash
set -euo pipefail

GPU=${1:?physical GPU index required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo 'GPU index must be 0..7' >&2; exit 2; }
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RUNTIME_CODE_ROOT="$RUNTIME_ROOT/code"
EVAL="$PROJECT_ROOT/code/research_propagation/evaluate_llama8_boolq_mmlu_20261022.py"
RESULT_ROOT="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_missing_boolq_mmlu_20261022"
SOURCE_MODEL="$RESULT_ROOT/source_bf16"
LABEL=llama31_8b_source_bf16_boolq_mmlu_20261022
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
for path in "$SOURCE_MODEL/config.json" "$EVAL"; do
  [[ -s "$path" ]] || { echo "missing evaluation input: $path" >&2; exit 2; }
done
mkdir -p "$RESULT_ROOT/logs"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$RUNTIME_CODE_ROOT:$RUNTIME_CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"
nohup "$PYTHON" -u "$EVAL" \
  --model "$SOURCE_MODEL" \
  --model-key llama31_8b_source_bf16 \
  --output "$RESULT_ROOT/${LABEL}.json" \
  --device cuda:0 --dtype bfloat16 --batch-size 8 --trust-remote-code \
  > "$RESULT_ROOT/logs/${LABEL}.log" 2>&1 < /dev/null &
pid=$!
printf '%s\t%s\t%s\t%s\n' "$GPU" llama31_8b_source_bf16 "$pid" "$RESULT_ROOT/logs/${LABEL}.log" >> "$RESULT_ROOT/launch_manifest.tsv"
printf '%s\n' "$pid"
