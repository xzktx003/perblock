#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PILOT_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_crossmodel_llama31_8b_20260921-0105/pilot"
SOURCE="/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/tcap_rejected_candidate_quality_diagnostic_llama31_8b_20260921-0133"
LOG_FILE="$RUN_DIR/console.log"

mkdir -p "$RUN_DIR"
[[ ! -s "$LOG_FILE" && ! -e "$RUN_DIR/final" && ! -e "$RUN_DIR/override_selection" ]]
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
[[ -s "$C4_ARROW" ]]
GPU0_USED_MIB="$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' '$1 == 0 {gsub(/ MiB/, "", $2); print $2}')"
[[ -n "$GPU0_USED_MIB" && "$GPU0_USED_MIB" -le 4096 ]]

python - "$PILOT_DIR" "$RUN_DIR/override_selection" "$SOURCE" "$ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

pilot, output, source, anchor = map(Path, sys.argv[1:])
output.mkdir(parents=True)
expected = {"tcap": [28], "local_error": [0]}
for lane, blocks in expected.items():
    gate = json.loads((pilot / "selection" / f"{lane}_selection.json").read_text())
    config = json.loads((pilot / lane / "candidate" / "exp_config.json").read_text())
    assert gate["accepted_blocks"] == []
    assert config["candidate_blocks"] == blocks
    assert config["candidate_generation_cost"]["executed_block_steps"] == 50
    candidate = (pilot / lane / "combined").resolve()
    override = {
        "anchor": str(anchor.resolve()),
        "candidate": str(candidate),
        "accepted_blocks": blocks,
        "exploratory_only_cirs_bypass": True,
        "reason": "diagnose benchmark quality of the pre-existing trained proposal after CIRS rejection; not a deployable method outcome",
        "original_cirs_selection": str((pilot / "selection" / f"{lane}_selection.json").resolve()),
        "training_config": {"source": str(source.resolve()), "w_bits": 3, "group_size": 128, "iters": 50},
    }
    (output / f"{lane}.json").write_text(json.dumps(override, indent=2) + "\n")
print("frozen_unfiltered_diagnostic_candidates=" + json.dumps(expected, sort_keys=True))
print("cirs_bypass_is_exploratory_only=true")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=quality characterization only for pre-existing CIRS-rejected single-block proposals"
echo "physical_gpu=0; concurrent_gpu_experiments=1; no parent retraining"
echo "gpu0_prelaunch_used_mib=$GPU0_USED_MIB"

for lane in tcap local_error; do
  FINAL_DIR="$RUN_DIR/final/$lane"
  FINAL_MODEL="$FINAL_DIR/model"
  mkdir -p "$FINAL_DIR"
  python -m research_propagation.compose_gptq_blocks \
    --anchor "$ANCHOR" --candidate "$PILOT_DIR/$lane/combined" \
    --selection "$RUN_DIR/override_selection/$lane.json" \
    --output-dir "$FINAL_MODEL" --manifest "$FINAL_DIR/composition_manifest.json"
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
    --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_ppl \
    --model "$FINAL_MODEL" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
    --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
    --seqlen 2048 --dtype bfloat16
  python -u -m research_propagation.evaluate_six_tasks \
    --model "$FINAL_MODEL" --model-key "tcap_rejected_diagnostic_llama31_8b_${lane}" \
    --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
    --batch-size 8 --dtype bfloat16
  python code/public_baselines/audit_effective_bitwidth.py \
    --reference-model "$SOURCE" --packed-model "$FINAL_MODEL" \
    --method "CIRS-rejected-diagnostic-${lane}-Llama31-8B-W3" \
    --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 \
    --output "$FINAL_DIR/effective_bitwidth.json"
done

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
