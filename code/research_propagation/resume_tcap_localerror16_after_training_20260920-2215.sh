#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_localerror16_qwen3_8b_20260920-2215"
PILOT_DIR="$RUN_DIR/pilot"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
PROBE="$PROJECT_ROOT/code/research_propagation/results/rauba_safe_reachable_cone_gate0_qwen3_8b_20260920-1803/probe.json"
CANDIDATE="$PILOT_DIR/local_error/candidate"
SELECTION="$PILOT_DIR/local_error/selection.json"
COMBINED="$PILOT_DIR/local_error/combined"
LOG_FILE="$RUN_DIR/resume_console.log"

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
[[ -d "$CANDIDATE" && ! -e "$COMBINED" && ! -e "$PILOT_DIR/selection" && ! -e "$RUN_DIR/final" ]]
[[ "$(sha256sum "$PROBE" | awk '{print $1}')" == "9b0df67c3cfa6f6b8a66ff6e7dd51d92755d731220e859fafa7ffd7fe63beccd" ]]

python - "$CANDIDATE/exp_config.json" "$PILOT_DIR/manifest.json" "$SELECTION" <<'PY'
import json
import sys

expected = [2, 1, 3, 0, 4, 5, 7, 8, 9, 11, 13, 15, 10, 14, 12, 17]
config = json.load(open(sys.argv[1]))
pilot = json.load(open(sys.argv[2]))
selection = json.load(open(sys.argv[3]))
assert config["candidate_blocks"] == expected
assert config["candidate_generation_cost"]["executed_block_steps"] == 800
assert config["candidate_generation_cost"]["physical_gpu"] == "0"
assert pilot["lanes"]["local_error"] == expected
assert selection["accepted_blocks"] == expected
print("trained_parent_manifest_verified=true; executed_block_steps=800")
PY

exec > >(tee -a "$LOG_FILE") 2>&1
date '+resume_start_local=%Y-%m-%dT%H:%M:%S%z'

python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" --selection "$SELECTION" \
  --output-dir "$COMBINED" --manifest "$PILOT_DIR/local_error/combination_manifest.json"
python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$PILOT_DIR/selection"

CIRS_SELECTION="$PILOT_DIR/selection/local_error_selection.json"
ACCEPTED_BLOCKS="$(python -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["accepted_blocks"])))' "$CIRS_SELECTION")"
if [[ -z "$ACCEPTED_BLOCKS" ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no block; final behavior remains exact AutoRound anchor"
else
  FINAL_DIR="$RUN_DIR/final/local_error"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$COMBINED" --selection "$CIRS_SELECTION" \
    --output-dir "$FINAL_MODEL" --manifest "$FINAL_DIR/composition_manifest.json"
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 \
    --c4-arrow /data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow \
    --split validation --max-samples 128 --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" --model-key tcap_control_local_error_top16_qwen3_8b \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method TCAP-control-local-error-top16-W3 --bits 3 --group-size 128 \
    --scale-bits 16 --zero-bits 3 --output "$FINAL_DIR/effective_bitwidth.json"
fi

date '+resume_finish_local=%Y-%m-%dT%H:%M:%S%z'
