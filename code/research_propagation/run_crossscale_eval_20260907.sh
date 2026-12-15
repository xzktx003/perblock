#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
MODEL=${1:?provide qwen14b or llama8b}
case "$MODEL" in
 qwen14b)
  ANCHOR=code/research_propagation/results/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829/model
  CANDIDATE=code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model
  TEACHER=/data01/datasets/Qwen3-14B ;;
 llama8b)
  ANCHOR=code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/model
  CANDIDATE=code/research_propagation/results/llama31_8b_w3_qdq_full_128x2048_i200_20260825/model
  TEACHER=/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct ;;
 *) exit 2 ;;
esac
RESULT="code/research_propagation/results/crossscale_${MODEL}_20260907-182000"
python code/research_propagation/evaluate_selection_controls.py --manifest "$RESULT/manifest.json" --lane certification --proposal "$RESULT/frozen_direct_proposal.json" --output "$RESULT/direct_certification.jsonl" > "$RESULT/certification.log" 2>&1
python code/research_propagation/certify_control_measurements.py --manifest "$RESULT/manifest.json" --proposal "$RESULT/frozen_direct_proposal.json" --measurements "$RESULT/direct_certification.jsonl" --output "$RESULT/direct_selection.json" > "$RESULT/certification_gate.log" 2>&1
python code/research_propagation/compose_gptq_blocks.py --anchor "$ANCHOR" --candidate "$CANDIDATE" --selection "$RESULT/direct_selection.json" --output-dir "$RESULT/model" --manifest "$RESULT/composition.json" > "$RESULT/composition.log" 2>&1
python code/research_propagation/evaluate_ppl.py --model "$RESULT/model" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$RESULT/model" --model-key "${MODEL}_direct_equal_queries" --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/public_baselines/audit_effective_bitwidth.py --reference-model "$TEACHER" --method "Direct-EqualQuery-${MODEL}" --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 --packed-model "$RESULT/model" --output "$RESULT/effective_bitwidth.json" > "$RESULT/effective_bitwidth.log" 2>&1
