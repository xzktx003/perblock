#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
DIRECTION=${1:?provide tessera_anchor or autoround_anchor}
AUTO=code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model
TESSERA=code/public_baselines/results/lightcompress_tesseraq_qwen3_4b_w3_native_pack_20260829/model
case "$DIRECTION" in
  tessera_anchor) ANCHOR="$TESSERA"; CANDIDATE="$AUTO" ;;
  autoround_anchor) ANCHOR="$AUTO"; CANDIDATE="$TESSERA" ;;
  *) exit 2 ;;
esac
RESULT="code/research_propagation/results/parent_pair_${DIRECTION}_20260907-153326"
if [[ -e "$RESULT" ]]; then exit 1; fi
mkdir -p "$RESULT"
python code/research_propagation/select_interaction_risk_blocks.py --anchor "$ANCHOR" --candidate "$CANDIDATE" --teacher /data01/datasets/Qwen3-4B-Instruct-2507 --output-dir "$RESULT/model" --selection-output "$RESULT/interaction_risk_selection.json" --skip-save-model --seqlen 2048 --screen-segments 8 --certification-segments 24 --shortlist-size 36 --max-set-size 12 --beam-width 256 --exact-screen-candidates 36 --min-nll-improvement 1e-5 --max-margin-violation-regression 0 --max-confident-flip-increase 0 --device cuda:0 --dtype bfloat16 > "$RESULT/selection.log" 2>&1
python code/research_propagation/certify_finite_resolution_risk.py --input "$RESULT/interaction_risk_selection.json" --output "$RESULT/finite_resolution_selection.json" > "$RESULT/certification.log" 2>&1
python code/research_propagation/compose_gptq_blocks.py --anchor "$ANCHOR" --candidate "$CANDIDATE" --selection "$RESULT/finite_resolution_selection.json" --output-dir "$RESULT/model" --manifest "$RESULT/composition.json" > "$RESULT/composition.log" 2>&1
python code/research_propagation/evaluate_ppl.py --model "$RESULT/model" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$RESULT/model" --model-key "qwen3_4b_parent_${DIRECTION}" --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/public_baselines/audit_effective_bitwidth.py --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 --method "CIRS-parent-${DIRECTION}" --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 --packed-model "$RESULT/model" --output "$RESULT/effective_bitwidth.json" > "$RESULT/effective_bitwidth.log" 2>&1
