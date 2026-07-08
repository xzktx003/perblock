#!/usr/bin/env bash
# Deprecated: all work runs on GPU0. Kept so old launch commands fail fast with a clear message.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$ROOT/logs/overnight_gpu7.log"
echo "[$(date '+%F %T')] gpu7 worker disabled — use GPU0: bash scripts/run_lr_ablation_master.sh 0" | tee -a "$LOG"
exit 0
