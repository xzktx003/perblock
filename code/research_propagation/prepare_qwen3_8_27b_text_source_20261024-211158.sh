#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CHECKPOINT_ROOT="$RUNTIME_ROOT/code/research_propagation/checkpoints"
TEXT_MODEL="$CHECKPOINT_ROOT/qwen3_8_27b_text_source_seed42_20261024-211158"
STATUS_ROOT="$CHECKPOINT_ROOT/qwen3_8_27b_text_source_seed42_20261024-211158_status"
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3.8-27B
ADAPTER="$RUNTIME_ROOT/code/research_propagation/spcr_qwen35_adapter_20261012.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

mkdir -p "$CHECKPOINT_ROOT" "$STATUS_ROOT"
if [[ -s "$STATUS_ROOT/PREPARED.txt" && -s "$TEXT_MODEL/language_scope_manifest.json" ]]; then
  echo "Qwen3.8-27B text-only source is already prepared"
  exit 0
fi
[[ ! -e "$TEXT_MODEL" ]] || { echo "refusing incomplete existing text source: $TEXT_MODEL" >&2; exit 2; }
[[ -s "$SOURCE/config.json" && -s "$SOURCE/model.safetensors.index.json" && -s "$ADAPTER" ]] || {
  echo "missing Qwen3.8-27B source or Qwen3.5 adapter" >&2
  exit 2
}
printf 'status=preparing\nsource=%s\noutput=%s\nstarted_at=%s\n' \
  "$SOURCE" "$TEXT_MODEL" "$(date --iso-8601=seconds)" > "$STATUS_ROOT/PREPARING.txt"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$STATUS_ROOT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES=
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PYTHONPATH="$RUNTIME_ROOT/code:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -u "$ADAPTER" --source "$SOURCE" --extract-text-output "$TEXT_MODEL" \
  2>&1 | tee "$STATUS_ROOT/preparation.log"

"$PYTHON" - "$TEXT_MODEL" "$SOURCE" <<'PY'
import json
import sys
from pathlib import Path

text_model, source = map(Path, sys.argv[1:])
config = json.loads((text_model / "config.json").read_text())
scope = json.loads((text_model / "language_scope_manifest.json").read_text())
assert config.get("model_type") == "qwen3_5_text"
assert config.get("architectures") == ["Qwen3_5ForCausalLM"]
assert int(config.get("num_hidden_layers", 0)) == 64
assert scope.get("source") == str(source.resolve())
assert scope.get("language_tensor_count") == 851
assert scope.get("all_retained_tensor_bytes_equal") is True
assert scope.get("gpu_or_quality_experiment_run") is False
PY

printf 'status=prepared\noutput=%s\nmanifest=%s\ncompleted_at=%s\n' \
  "$TEXT_MODEL" "$TEXT_MODEL/language_scope_manifest.json" "$(date --iso-8601=seconds)" \
  > "$STATUS_ROOT/PREPARED.txt"
rm -f "$STATUS_ROOT/PREPARING.txt"
