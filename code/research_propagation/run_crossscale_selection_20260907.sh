#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
MODEL=${1:?provide qwen14b or llama8b}
case "$MODEL" in qwen14b|llama8b) ;; *) exit 2 ;; esac
RESULT="code/research_propagation/results/crossscale_${MODEL}_20260907-182000"
python code/research_propagation/evaluate_selection_controls.py --manifest "$RESULT/manifest.json" --lane independent --output "$RESULT/independent_measurements.jsonl" > "$RESULT/independent.log" 2>&1
python code/research_propagation/evaluate_selection_controls.py --manifest "$RESULT/manifest.json" --lane direct --output "$RESULT/direct_measurements.jsonl" > "$RESULT/direct.log" 2>&1
