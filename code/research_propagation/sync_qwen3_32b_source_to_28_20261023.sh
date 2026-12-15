#!/usr/bin/env bash
set -euo pipefail

# Resumable transfer of the exact Qwen3-32B source checkpoint from the local
# dataset mount to server 28 for the missing paired main-table experiments.
LOCAL_SOURCE=/data01/datasets/Qwen3-32B
REMOTE_HOST=10.30.0.28
REMOTE_TARGET=/data01/home/zukang.xu/.cache/models/Qwen3-32B
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RECEIPT_DIR="$PROJECT_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_32b_source_sync_20261023-0515"
REMOTE_PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

[[ -s "$LOCAL_SOURCE/config.json" && -s "$LOCAL_SOURCE/model.safetensors.index.json" ]] || {
  echo "missing Qwen3-32B source files under $LOCAL_SOURCE" >&2
  exit 2
}
mkdir -p "$RECEIPT_DIR"
exec > >(tee -a "$RECEIPT_DIR/transfer.log") 2>&1
printf 'source=%s\nremote_host=%s\nremote_target=%s\nstarted_at=%s\n' \
  "$LOCAL_SOURCE" "$REMOTE_HOST" "$REMOTE_TARGET" "$(date --iso-8601=seconds)" \
  > "$RECEIPT_DIR/transfer_manifest.txt"
find "$LOCAL_SOURCE" -maxdepth 1 -type f -printf '%f\t%s\n' | sort \
  > "$RECEIPT_DIR/source_files.tsv"

ssh "$REMOTE_HOST" mkdir -p "$REMOTE_TARGET"
while IFS=$'\t' read -r name expected_size; do
  [[ -n "$name" ]] || continue
  remote_size=$(ssh "$REMOTE_HOST" stat -c %s "$REMOTE_TARGET/$name" 2>/dev/null || true)
  if [[ "$remote_size" == "$expected_size" ]]; then
    printf 'already_complete=%s bytes=%s\n' "$name" "$remote_size"
    continue
  fi
  printf 'transferring=%s bytes=%s\n' "$name" "$expected_size"
  scp -p -l 960000 "$LOCAL_SOURCE/$name" "$REMOTE_HOST:$REMOTE_TARGET/$name"
  remote_size=$(ssh "$REMOTE_HOST" stat -c %s "$REMOTE_TARGET/$name")
  [[ "$remote_size" == "$expected_size" ]] || {
    echo "size mismatch for $name: expected=$expected_size actual=$remote_size" >&2
    exit 1
  }
  printf 'verified_file=%s bytes=%s\n' "$name" "$remote_size"
done < "$RECEIPT_DIR/source_files.tsv"

ssh "$REMOTE_HOST" "$REMOTE_PYTHON" - "$REMOTE_TARGET" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
index = json.loads((root / "model.safetensors.index.json").read_text())
shards = sorted(set(index["weight_map"].values()))
missing = [name for name in shards if not (root / name).is_file()]
if config.get("model_type") != "qwen3" or int(config.get("num_hidden_layers", 0)) != 64:
    raise SystemExit("remote Qwen3-32B config identity mismatch")
if len(shards) != 17 or missing:
    raise SystemExit(f"remote checkpoint incomplete: shards={len(shards)}, missing={missing}")
total = sum((root / name).stat().st_size for name in shards)
print(json.dumps({"status": "verified", "model_type": config["model_type"],
                  "layers": config["num_hidden_layers"], "shard_count": len(shards),
                  "shard_bytes": total}, ensure_ascii=False))
PY

printf 'completed_at=%s\nremote_target=%s\nstatus=verified\n' \
  "$(date --iso-8601=seconds)" "$REMOTE_TARGET" \
  > "$RECEIPT_DIR/COMPLETED.txt"
