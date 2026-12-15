#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
RESULT=code/research_propagation/results/cirs_paired_replay_20260907-145232
MODEL=code/research_propagation/results/qwen3_4b_w3_finite_resolution_cirs_20260906/model
if [[ -e "$RESULT" ]]; then exit 1; fi
mkdir -p "$RESULT"
python code/research_propagation/evaluate_ppl.py --model "$MODEL" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$MODEL" --model-key qwen3_4b_cirs_paired_replay --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/research_propagation/paired_quality_intervals.py --left "$RESULT" --right code/research_propagation/results/direct_search_20260907-135143 --output "$RESULT/cirs_vs_direct_intervals.json" > "$RESULT/paired.log" 2>&1
