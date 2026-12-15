#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=${1:?IFEval batch root required}
RESULT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021
STAMP=20261026-191901
KEYS=(qwen3_8b_anchor_ifeval qwen3_14b_anchor_ifeval qwen3_32b_anchor_ifeval llama31_8b_spcr_ifeval qwen3_8b_spcr_ifeval qwen3_14b_spcr_ifeval qwen3_32b_spcr_ifeval)
GPUS=(4 4 4 4 6 6 6)
mkdir -p "$ROOT"
while :; do
  pending=0
  failed=0
  for i in "${!KEYS[@]}"; do
    output="$RESULT_ROOT/${KEYS[$i]}_gpu${GPUS[$i]}_dispatch_$STAMP"
    if [[ -s "$output/COMPLETED.txt" ]]; then
      continue
    elif [[ -s "$output/FAILED.txt" ]]; then
      failed=$((failed + 1))
    else
      pending=$((pending + 1))
    fi
  done
  if (( pending == 0 )); then
    if (( failed == 0 )); then
      printf 'status=complete\ncompleted_cells=%s\ncompleted_at=%s\n' "${#KEYS[@]}" "$(date --iso-8601=seconds)" > "$ROOT/COMPLETED.txt"
    else
      printf 'status=failed\ncompleted_cells=%s\nfailed_cells=%s\nfailed_at=%s\n' \
        "$((${#KEYS[@]} - failed))" "$failed" "$(date --iso-8601=seconds)" > "$ROOT/FAILED.txt"
    fi
    exit 0
  fi
  sleep 60
done
