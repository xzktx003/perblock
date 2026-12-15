#!/usr/bin/env bash
set -euo pipefail

# Freeze one train-only full-depth selector for the Llama-2-7B parameter grid.
# Args: physical-gpu run-label
GPU=${1:?physical GPU index required}
LABEL=${2:?timestamped preparation label required}

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--NousResearch--Llama-2-7b-hf/snapshots/8efe6c9b93655b934e27bd9981e3ec13e55aee9d
ANCHOR="$RESULT_ROOT/llama2_7b_autoround_w3a16g128_20261021-1850"
ROLE_MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/llama2_7b_spcr_roles_split42_seed42_source4x2048_20261023.json"
PREP_DIR="$RESULT_ROOT/$LABEL"
PROBE_DIR="$RESULT_ROOT/llama2_7b_spcr_train_probe_20261023-0501"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/llama2_7b_spcr_rc2a_selector_20261023-0501.json"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

for path in "$SOURCE/config.json" "$ANCHOR/config.json" "$ANCHOR/model.safetensors.index.json"; do
  [[ -s "$path" ]] || { echo "missing selector input: $path" >&2; exit 2; }
done
[[ ! -e "$PREP_DIR" ]] || { echo "refusing to reuse $PREP_DIR" >&2; exit 2; }
mkdir -p "$PREP_DIR" "$RESULT_ROOT/logs" "$(dirname "$ROLE_MANIFEST")" "$(dirname "$SELECTOR")"
exec > >(tee -a "$PREP_DIR/preparation.log") 2>&1

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

if [[ ! -s "$ROLE_MANIFEST" ]]; then
  "$PYTHON" -u "$CODE_ROOT/research_propagation/data_role_manifest.py" \
    --tokenizer "$SOURCE" --output "$ROLE_MANIFEST" --source-segments 4 \
    --source-pool-segments 16 --seed 42 --split-seed 42
fi

"$PYTHON" - "$SOURCE" "$ANCHOR" "$ROLE_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

source, anchor, manifest = map(Path, sys.argv[1:])
src = json.loads((source / "config.json").read_text())
anc = json.loads((anchor / "config.json").read_text())
quant = json.loads((anchor / "quantization_config.json").read_text())
assert src.get("num_hidden_layers") == anc.get("num_hidden_layers") == 32
assert src.get("model_type") == anc.get("model_type") == "llama"
assert int(quant.get("bits", -1)) == 3 and int(quant.get("group_size", -1)) == 128
payload = json.loads(manifest.read_text())
assert payload.get("seed") == payload.get("split_seed") == 42
assert payload.get("seqlen") == 2048
print(json.dumps({"depth": src["num_hidden_layers"], "model_type": src["model_type"],
                  "bits": quant["bits"], "group_size": quant["group_size"],
                  "role_manifest": str(manifest), "status": "preflight_passed"}))
PY

if [[ ! -s "$PROBE_DIR/probe.json" ]]; then
  "$PYTHON" -u -m research_propagation.probe_lcg_reachable_descent_cone \
    --source "$SOURCE" --anchor "$ANCHOR" --output "$PROBE_DIR" \
    --segments 4 --seqlen 2048 --selected-count 32 --selection-method lcg \
    --bits 3 --group-size 128 --trust-remote-code
fi

if [[ ! -s "$SELECTOR" ]]; then
  "$PYTHON" -u "$CODE_ROOT/research_propagation/select_rc2a_candidate_blocks.py" \
    --probe "$PROBE_DIR/probe.json" --output "$SELECTOR" \
    --candidate-budget 4 --confidence-z 1.0 --residual-weight 1.0 --curvature-weight 2.0
fi

"$PYTHON" - "$PROBE_DIR/probe.json" "$SELECTOR" "$ROLE_MANIFEST" "$PREP_DIR/freeze_manifest.json" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

probe_path, selector_path, roles_path, output = map(Path, sys.argv[1:])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
queue = selector.get("ordered_acquisition_queue")
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert probe.get("validation_or_test_input") is None
freeze = {
    "method": "Llama2-7B-RC2A-fused-SPCR-train-selector-v1",
    "model": "Llama-2-7B",
    "source": probe["source"],
    "anchor": probe["anchor"],
    "depth": selector["depth"],
    "probe": str(probe_path.resolve()),
    "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "data_role_manifest": str(roles_path.resolve()),
    "data_role_manifest_sha256": hashlib.sha256(roles_path.read_bytes()).hexdigest(),
    "frozen_candidate_queue": queue,
    "candidate_budget": 4,
    "quality_metrics_read": False,
    "heldout_or_test_read": False,
    "seed": roles["seed"],
    "split_seed": roles["split_seed"],
    "frozen_at_unix": time.time(),
}
output.write_text(json.dumps(freeze, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"status": "selector_frozen", "queue": queue,
                  "freeze_manifest": str(output.resolve())}, ensure_ascii=False))
PY

printf 'completed_at=%s\nprobe=%s\nselector=%s\nrole_manifest=%s\nfreeze_manifest=%s\n' \
  "$(date --iso-8601=seconds)" "$PROBE_DIR/probe.json" "$SELECTOR" "$ROLE_MANIFEST" "$PREP_DIR/freeze_manifest.json" \
  > "$PREP_DIR/COMPLETED.txt"
