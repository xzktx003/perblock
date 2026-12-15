#!/usr/bin/env bash
set -euo pipefail

SOURCE=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model
TARGET=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/code/research_propagation/results/spcr_E14_fused_band_qwen3_14b_local_20261016-1254/spcr_E14_qwen3_14b_fused_band_autoround_b2_seed42_20261016-1254/quality/quality/final/model
HOST=10.30.0.28

[[ -s "$SOURCE/config.json" && -s "$SOURCE/model.safetensors.index.json" ]] || {
  echo "Qwen3-14B SPCR checkpoint source is incomplete: $SOURCE" >&2
  exit 2
}

ssh "$HOST" "mkdir -p '$TARGET'; rm -f '$TARGET/QWEN14_SPCR_TRANSFER_COMPLETE.txt'"
sftp_batch=$(mktemp)
{
  printf 'cd %s\n' "$TARGET"
  while IFS= read -r -d '' file; do
    printf 'put %s %s\n' "$file" "${file##*/}"
  done < <(find "$SOURCE" -maxdepth 1 -type f -print0)
} > "$sftp_batch"
sftp -b "$sftp_batch" "$HOST"
rm -f "$sftp_batch"
ssh "$HOST" "printf 'status=complete\\ncompleted_at=%s\\n' \"\$(date --iso-8601=seconds)\" > '$TARGET/QWEN14_SPCR_TRANSFER_COMPLETE.txt'"
mkdir -p code/research_propagation/results/logs/qwen14_spcr_gpu28_transfer_20261025
echo "completed_at=$(date --iso-8601=seconds)" \
  > code/research_propagation/results/logs/qwen14_spcr_gpu28_transfer_20261025/TRANSFER_COMPLETE.txt
