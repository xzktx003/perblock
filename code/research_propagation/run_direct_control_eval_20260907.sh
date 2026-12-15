#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
RESULT=code/research_propagation/results/direct_search_20260907-135143
ANCHOR=code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model
CANDIDATE=code/research_propagation/results/qwen3_4b_w3_qdq_full_128x2048_i200_20260825/model
python code/research_propagation/compose_gptq_blocks.py --anchor "$ANCHOR" --candidate "$CANDIDATE" --selection "$RESULT/direct_selection.json" --output-dir "$RESULT/model" --manifest "$RESULT/composition.json" > "$RESULT/composition.log" 2>&1
python code/research_propagation/evaluate_ppl.py --model "$RESULT/model" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$RESULT/model" --model-key qwen3_4b_direct_equal_queries --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/public_baselines/audit_effective_bitwidth.py --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 --method Direct-EqualQuery-W3 --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 --packed-model "$RESULT/model" --output "$RESULT/effective_bitwidth.json" > "$RESULT/effective_bitwidth.log" 2>&1
