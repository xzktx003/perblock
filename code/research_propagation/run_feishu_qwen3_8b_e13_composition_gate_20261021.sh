#!/usr/bin/env bash
set -euo pipefail

# Compare composition semantics and final CIRS gate on one frozen E13 library.
# Args: physical-gpu sequential|independent on|off run-label candidate-run-dir candidate-lane
GPU=${1:?physical GPU index required}
COMPOSITION=${2:?composition must be sequential or independent}
FINAL_GATE=${3:?final gate must be on or off}
LABEL=${4:?timestamped run label required}
LIBRARY_RUN_DIR=${5:?frozen candidate run directory required}
LIBRARY_LANE=${6:?frozen candidate lane required}

RUNTIME_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/table_fill_runtime_20261021
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$RUNTIME_ROOT/code"
OUT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021/$LABEL"
LOG_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021/logs"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
MANIFEST="$PROJECT_ROOT/code/research_propagation/configs/data_roles/qwen3_8b_spcr_roles_split42_seed42_source4x2048.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow

[[ "$COMPOSITION" == sequential || "$COMPOSITION" == independent ]] || { echo "invalid composition mode" >&2; exit 2; }
[[ "$FINAL_GATE" == on || "$FINAL_GATE" == off ]] || { echo "invalid final gate setting" >&2; exit 2; }
for path in "$SOURCE/config.json" "$LIBRARY_RUN_DIR/result_summary.json" "$LIBRARY_RUN_DIR/frozen/freeze_manifest.json" "$LIBRARY_RUN_DIR/exact/$LIBRARY_LANE/probe.json" "$LIBRARY_RUN_DIR/exact/$LIBRARY_LANE/combined/model.safetensors.index.json" "$ANCHOR/config.json" "$MANIFEST" "$C4_ARROW"; do
  [[ -e "$path" ]] || { echo "missing frozen E13 input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$LOG_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

GATE_ARGS=(--final-gate)
if [[ "$FINAL_GATE" == off ]]; then GATE_ARGS=(--no-final-gate); fi
"$PYTHON" -u code/research_propagation/run_budget_control_quality.py \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --source-run-dir "$LIBRARY_RUN_DIR" \
  --lane "$LIBRARY_LANE" \
  --run-dir "$OUT" \
  --c4-arrow "$C4_ARROW" \
  --model-key "qwen3_8b_${LABEL}" \
  --bitwidth-method "Qwen3-8B-E13-${LABEL}-W3A16-G128" \
  --bits 3 \
  --group-size 128 \
  --data-role-manifest "$MANIFEST" \
  --composition-mode "$COMPOSITION" \
  "${GATE_ARGS[@]}" \
  > "$LOG_ROOT/${LABEL}.quality.log" 2>&1

printf 'completed_at=%s\nresult_summary=%s\n' "$(date --iso-8601=seconds)" "$OUT/result_summary.json" \
  > "$OUT/COMPLETED.txt"
