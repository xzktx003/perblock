#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
MODEL=${1:?provide qwen14b or llama8b}
RESULT="code/research_propagation/results/crossscale_${MODEL}_20260907-182000/cirs_replay"
if [[ -e "$RESULT" ]]; then exit 1; fi
case "$MODEL" in
 qwen14b)
  CIRSMODEL=code/research_propagation/results/qwen3_14b_w3_cirs_pack_bridge_20260906-083511/model
  test -d "$CIRSMODEL"
  mkdir -p "$RESULT" ;;
 llama8b)
  mkdir -p "$RESULT"
  CIRSMODEL="$RESULT/model"
  python code/research_propagation/compose_gptq_blocks.py --anchor code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model --candidate code/research_propagation/results/llama31_8b_w3_qdq_full_128x2048_i200_20260825/model --selection code/research_propagation/results/llama31_8b_w3_cirs_finite_8x24_20260906-214518/finite_resolution_selection.json --output-dir "$CIRSMODEL" --manifest "$RESULT/composition.json" > "$RESULT/composition.log" 2>&1 ;;
 *) exit 2 ;;
esac
python code/research_propagation/evaluate_ppl.py --model "$CIRSMODEL" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$CIRSMODEL" --model-key "${MODEL}_cirs_paired_replay" --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/research_propagation/paired_quality_intervals.py --left "$RESULT" --right "code/research_propagation/results/crossscale_${MODEL}_20260907-182000" --output "$RESULT/cirs_vs_direct_intervals.json" > "$RESULT/paired.log" 2>&1
