#!/usr/bin/env bash
set -euo pipefail

# Args: comma-separated physical GPUs (3 GPUs), block index, timestamped label.
GPU_LIST=${1:?physical GPU list required}
BLOCK=${2:?block index required}
LABEL=${3:?timestamped output label required}
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SELECTOR="$PROJECT_ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_qwen3_8b_soft3_hard4_20260928-1500/frozen/selector.json"
MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/qwen3_8b_spcr_roles_split42_seed42_source4x2048.json"
IFS=, read -r -a GPUS <<< "$GPU_LIST"
[[ ${#GPUS[@]} -eq 3 ]] || { echo "Table D requires 3 GPUs per block task" >&2; exit 2; }
for gpu in "${GPUS[@]}"; do [[ "$gpu" =~ ^[0-7]$ ]] || { echo "invalid GPU: $gpu" >&2; exit 2; }; done
[[ "$BLOCK" == 33 || "$BLOCK" == 34 ]] || { echo "registered Table D blocks are 33 and 34" >&2; exit 2; }
OUT="$RESULT_ROOT/$LABEL"
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT" "$RESULT_ROOT/logs"

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"
STARTED_AT=$(date --iso-8601=seconds)
printf 'gpu_list=%s\nblock=%s\nstarted_at=%s\nsource_shard_gpus=2\nanchor_shard_gpus=1\n' \
  "$GPU_LIST" "$BLOCK" "$STARTED_AT" > "$OUT/config.txt"
"$PYTHON" -u -m research_propagation.run_tableD_direction_consistency_20261024 \
  --source "$SOURCE" --anchor "$ANCHOR" --selector "$SELECTOR" --manifest "$MANIFEST" \
  --output "$OUT" --block "$BLOCK" > "$RESULT_ROOT/logs/${LABEL}.log" 2>&1
REPORT="$PROJECT_ROOT/report/${LABEL}_实验报告.md"
cp "$OUT/report.md" "$REPORT"
printf 'status=complete\nblock=%s\ncompleted_at=%s\nreport=%s\n' \
  "$BLOCK" "$(date --iso-8601=seconds)" "$REPORT" > "$OUT/COMPLETED.txt"
