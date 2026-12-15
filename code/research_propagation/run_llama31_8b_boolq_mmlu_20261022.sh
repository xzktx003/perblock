#!/usr/bin/env bash
set -euo pipefail
GPU_AUTOROUND=${1:?GPU for AutoRound required}
GPU_SPCR=${2:?GPU for SPCR E15 required}
[[ "$GPU_AUTOROUND" =~ ^[0-7]$ && "$GPU_SPCR" =~ ^[0-7]$ ]] || { echo 'GPU indices must be 0..7' >&2; exit 2; }
[[ "$GPU_AUTOROUND" != "$GPU_SPCR" ]] || { echo 'use distinct GPUs for paired evaluations' >&2; exit 2; }
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$PROJECT_ROOT/code/research_propagation"
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RUNTIME_CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/results/llama31_8b_missing_boolq_mmlu_20261022"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
AUTO_MODEL="$CODE_ROOT/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
SPCR_MODEL="$RESULT_ROOT/spcr_E15_seed42/model"
EVAL="$CODE_ROOT/evaluate_llama8_boolq_mmlu_20261022.py"
for path in "$AUTO_MODEL/config.json" "$SPCR_MODEL/config.json" "$EVAL"; do
  [[ -e "$path" ]] || { echo "missing evaluation input: $path" >&2; exit 2; }
done
mkdir -p "$RESULT_ROOT/logs"
export PYTHONPATH="$RUNTIME_CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$RUNTIME_CODE_ROOT:$RUNTIME_CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
export PERBLOCK_OS_CPU_COUNT_CAP=1
cd "$RUNTIME_ROOT"
launch() {
  local gpu=$1 model=$2 key=$3 tag=$4
  nohup bash -c 'export CUDA_VISIBLE_DEVICES="$1" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1; exec "$2" -u "$3" --model "$4" --model-key "$5" --output "$6" --device cuda:0 --dtype bfloat16 --batch-size 8 --trust-remote-code' _ "$gpu" "$PYTHON" "$EVAL" "$model" "$key" "$RESULT_ROOT/${tag}.json" > "$RESULT_ROOT/logs/${tag}.log" 2>&1 < /dev/null &
  printf '%s\t%s\t%s\t%s\n' "$gpu" "$key" "$!" "$RESULT_ROOT/logs/${tag}.log" >> "$RESULT_ROOT/launch_manifest.tsv"
}
launch "$GPU_AUTOROUND" "$AUTO_MODEL" llama31_8b_autoround_w3a16g128 llama31_8b_autoround_boolq_mmlu_20261022
launch "$GPU_SPCR" "$SPCR_MODEL" llama31_8b_spcr_e15_w3a16g128 llama31_8b_spcr_e15_boolq_mmlu_20261022
date --iso-8601=seconds > "$RESULT_ROOT/started_at.txt"
