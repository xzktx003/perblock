#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
exec bash "$PROJECT_ROOT/code/research_propagation/dispatch_missing_gapfill_six_card_gpu28_20261026.sh" "$@"
