#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
SOURCE="$RESULT_ROOT/llama31_8b_spcr_ifeval_gpu7_dispatch_20261026-194640"
ALIAS="$RESULT_ROOT/llama31_8b_spcr_ifeval_gpu4_dispatch_20261026-191901"
STATE="$PROJECT_ROOT/code/research_propagation/results/llama31_8b_ifeval_alias_20261026-2015"
mkdir -p "$STATE"
printf 'source=%s\nalias=%s\nstarted_at=%s\n' \
  "$SOURCE" "$ALIAS" "$(date --iso-8601=seconds)" > "$STATE/state.txt"

while [[ ! -s "$SOURCE/COMPLETED.txt" && ! -s "$SOURCE/FAILED.txt" ]]; do sleep 60; done
if [[ -s "$SOURCE/COMPLETED.txt" ]]; then
  if [[ ! -e "$ALIAS" && ! -L "$ALIAS" ]]; then
    ln -s "$SOURCE" "$ALIAS"
  fi
  printf 'status=aliased\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$STATE/COMPLETED.txt"
else
  printf 'status=failed_source\ncompleted_at=%s\n' "$(date --iso-8601=seconds)" > "$STATE/FAILED.txt"
fi
