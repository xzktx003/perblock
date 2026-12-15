#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
STAMP=20261023-181100
GPU=${1:-3}
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SPEC="$PROJECT_ROOT/code/research_propagation/configs/qwen3_32b_autoround_efficiency_${STAMP}.json"
OUTPUT="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_autoround_efficiency_${STAMP}/benchmark.json"

mkdir -p "$(dirname "$OUTPUT")"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" -u "$PROJECT_ROOT/code/research_propagation/benchmark_spcr_deployment_20261012.py" \
  --model-specs "$SPEC" \
  --output "$OUTPUT" \
  --loader transformers \
  --dtype bfloat16 \
  --device cuda:0 \
  --batch-sizes 1 \
  --context-lengths 2048 \
  --output-tokens 128 \
  --warmup-iters 10 \
  --measure-iters 30 \
  --seed 42 \
  --trust-remote-code \
  --peer-wait-timeout-seconds 0
