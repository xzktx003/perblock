#!/usr/bin/env bash
# Archive iters=300 checkpoints & eval artifacts before iters=200 full rerun.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
ARCHIVE="$ROOT/results/archive_iters300_${STAMP}"
mkdir -p "$ARCHIVE"

log() { echo "[$(date '+%F %T')] $*"; }

move_if_exists() {
  local src="$1"
  [[ -e "$src" ]] || return 0
  local dest="$ARCHIVE/$(basename "$src")"
  log "archive $src"
  mv "$src" "$dest"
}

for model in qwen3_8b qwen35_9b; do
  bit4="$ROOT/results/${model}/bit4"
  [[ -d "$bit4" ]] || continue
  mkdir -p "$ARCHIVE/${model}"
  mv "$bit4" "$ARCHIVE/${model}/bit4" 2>/dev/null || true
  mkdir -p "$bit4"
done

# Keep FP eval source paths external; wipe only local downstream partials already moved with bit4.

log "archive done -> $ARCHIVE"
echo "$ARCHIVE" >"$ROOT/results/.last_iters300_archive"
