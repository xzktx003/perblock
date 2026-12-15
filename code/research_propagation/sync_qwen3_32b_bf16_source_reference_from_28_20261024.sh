#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
REMOTE=10.30.0.28
SSH_PORT=61282
REMOTE_PROJECT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
REMOTE_QUEUE="$REMOTE_PROJECT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021/logs/qwen3_32b_bf16_source_reference_after_spcr_20261024"
LOCAL_RESULT_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/results/feishu_gaps_20261021"
LOCAL_LOG_ROOT="$LOCAL_RESULT_ROOT/logs"
SYNC_LOG="$LOCAL_LOG_ROOT/qwen3_32b_bf16_source_reference_sync_20261024.log"
mkdir -p "$LOCAL_RESULT_ROOT" "$LOCAL_LOG_ROOT"
exec > >(tee -a "$SYNC_LOG") 2>&1

remote_ssh() {
  ssh -p "$SSH_PORT" -o BatchMode=yes -o ConnectTimeout=10 "$REMOTE" "$@"
}

while ! remote_ssh "test -s '$REMOTE_QUEUE/DISPATCHED.txt'"; do sleep 300; done
dispatch=$(remote_ssh "cat '$REMOTE_QUEUE/DISPATCHED.txt'")
OUTPUT=$(awk -F= '$1 == "output" {print $2; exit}' <<< "$dispatch")
LABEL=$(awk -F= '$1 == "label" {print $2; exit}' <<< "$dispatch")
[[ -n "$OUTPUT" && -n "$LABEL" ]] || { echo "dispatch receipt missing output or label"; exit 2; }
echo "tracking $LABEL at $OUTPUT"

status=
while :; do
  if remote_ssh "test -s '$OUTPUT/COMPLETED.txt'"; then status=complete; break; fi
  if remote_ssh "test -s '$OUTPUT/FAILED.txt'"; then status=failed; break; fi
  sleep 300
done

scp -P "$SSH_PORT" -r "$REMOTE:$OUTPUT" "$LOCAL_RESULT_ROOT/"
scp -P "$SSH_PORT" -r "$REMOTE:$REMOTE_QUEUE" "$LOCAL_LOG_ROOT/"
STAMP=${LABEL#qwen3_32b_bf16_source_reference_}
REMOTE_REPORT="$REMOTE_PROJECT/report/qwen3_32b_bf16_source_reference_${STAMP}_实验报告.md"
if remote_ssh "test -s '$REMOTE_REPORT'"; then
  scp -P "$SSH_PORT" "$REMOTE:$REMOTE_REPORT" "$PROJECT_ROOT/report/"
fi
printf 'status=%s\nsynced_at=%s\nremote_output=%s\nlabel=%s\n' \
  "$status" "$(date --iso-8601=seconds)" "$OUTPUT" "$LABEL" > "$LOCAL_RESULT_ROOT/$LABEL/SYNCED.txt"
echo "sync finished: status=$status label=$LABEL"
