#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
QUEUE_ROOT="$RESULT_ROOT/logs/table3_llama2_deployment_after_tableD_20261024"
TABLED_ROOT="$RESULT_ROOT/logs/tableD_direction_consistency_after_tableH_20261024"
ANCHOR="$RESULT_ROOT/llama2_7b_autoround_w3a16g128_20261021-1850"
SPCR_ROOT="$RESULT_ROOT/llama2_7b_spcr_e13_beta0p425_gamma0p65_wave4_20261023-091930/quality/quality/final"
SPCR="$SPCR_ROOT/model"
RUNNER="$PROJECT_ROOT/code/research_propagation/run_table3_deployment_pair_20261024.sh"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SPECS="$QUEUE_ROOT/llama2_7b_main_pair_model_specs.json"

mkdir -p "$QUEUE_ROOT"
if [[ -s "$QUEUE_ROOT/DISPATCHED.txt" ]]; then
  echo "Llama2 Table 3 deployment already dispatched"
  exit 0
fi
if [[ -s "$QUEUE_ROOT/watcher.pid" ]]; then
  old_pid=$(<"$QUEUE_ROOT/watcher.pid")
  if [[ "$old_pid" =~ ^[0-9]+$ ]] && kill -0 "$old_pid" 2>/dev/null; then
    old_state=$(awk '{print $3}' "/proc/$old_pid/stat" 2>/dev/null || true)
    if [[ -n "$old_state" && "$old_state" != Z ]]; then
      echo "dispatcher already active: pid=$old_pid"
      exit 0
    fi
  fi
fi
printf '%s\n' "$$" > "$QUEUE_ROOT/watcher.pid"
printf 'pid=%s\nstarted_at=%s\n' "$$" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/watcher_state.txt"

[[ -s "$RUNNER" && -s "$ANCHOR/config.json" && -s "$SPCR/config.json" ]] || {
  echo "missing Llama2 Table 3 inputs" >&2
  exit 2
}
[[ -s "$SPCR_ROOT/composition_manifest.json" && -s "$SPCR_ROOT/effective_bitwidth.json" ]] || {
  echo "missing Llama2 SPCR composition or bitwidth audit" >&2
  exit 2
}
"$PYTHON" - "$SPCR_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
quality = json.loads((root.parent.parent / "result_summary.json").read_text())
composition = json.loads((root / "composition_manifest.json").read_text())
bitwidth = json.loads((root / "effective_bitwidth.json").read_text())
tasks = json.loads((root.parent.parent / "llama8_tasks_full.json").read_text())
accepted = sorted(int(v) for v in quality.get("accepted_blocks", []))
assert quality.get("status") == "complete"
assert accepted == [0, 10, 14, 15]
assert accepted == sorted(int(v) for v in composition.get("accepted_blocks", []))
assert round(float(quality["wikitext2_ppl"]), 4) == 6.1746
assert round(float(quality["c4_ppl_128x2048"]), 4) == 9.6272
assert tasks.get("complete") is True and int(tasks.get("completed_tasks", 0)) == 8
packed = bitwidth.get("packed_checkpoint", {})
assert abs(float(packed["effective_average_bits"]) - 3.6489) < 0.0001
PY

cat > "$SPECS" <<JSON
[
  {"label":"Llama2-7B AutoRound W3G128 anchor","path":"$ANCHOR","accepted_blocks":[],"representation":"packed","comparison_group":"table3_llama2_7b","effective_bitwidth":3.6489,"model":"Llama2-7B","method":"AutoRound anchor"},
  {"label":"Llama2-7B SPCR E13 beta0.425 gamma0.65","path":"$SPCR","accepted_blocks":[0,10,14,15],"representation":"packed","comparison_group":"table3_llama2_7b","effective_bitwidth":3.6489,"model":"Llama2-7B","method":"fused SPCR E13"}
]
JSON

while [[ ! -s "$TABLED_ROOT/DISPATCHED.txt" ]]; do sleep 60; done
mapfile -t TABLEH_GPUS < <(awk -F= '/^tableH_gpus=/ {gsub(/,/,"\n",$2); print $2}' "$TABLED_ROOT/watcher_state.txt" | sort -n)
((${#TABLEH_GPUS[@]} == 2)) || { echo "Table H GPU reservation unavailable" >&2; exit 1; }

mapfile -t TABLED_PIDS < <(awk -F= '$1 == "pid" {print $2}' "$TABLED_ROOT/dispatch.log")
((${#TABLED_PIDS[@]} == 2)) || { echo "expected two Table D runner receipts" >&2; exit 1; }
tabled_runners_alive() {
  local pid state
  for pid in "${TABLED_PIDS[@]}"; do
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    [[ -r "/proc/$pid/stat" ]] || continue
    state=$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)
    [[ -n "$state" && "$state" != Z ]] && return 0
  done
  return 1
}
while tabled_runners_alive; do sleep 60; done

gpu_is_free() {
  local gpu uuid used apps
  gpu=$1
  IFS=, read -r uuid used < <(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits | awk -F, '{gsub(/[[:space:]]/,"",$1);gsub(/[[:space:]]/,"",$2);print $1 "," $2}')
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
  [[ "$used" =~ ^[0-9]+$ ]] && (( used <= 2048 )) && ! grep -Fq "$uuid" <<< "$apps"
}
mapfile -t FREE_GPUS < <(for gpu in 0 1 2 3 4 5 6 7; do
  [[ "$gpu" == "${TABLEH_GPUS[0]}" || "$gpu" == "${TABLEH_GPUS[1]}" ]] && continue
  gpu_is_free "$gpu" && printf '%s\n' "$gpu"
done)
while ((${#FREE_GPUS[@]} == 0)); do
  sleep 60
  mapfile -t FREE_GPUS < <(for gpu in 0 1 2 3 4 5 6 7; do
    [[ "$gpu" == "${TABLEH_GPUS[0]}" || "$gpu" == "${TABLEH_GPUS[1]}" ]] && continue
    gpu_is_free "$gpu" && printf '%s\n' "$gpu"
  done)
done

GPU=${FREE_GPUS[0]}
STAMP=$(date +%Y%m%d-%H%M%S)
LABEL="table3_llama2_7b_main_pair_${STAMP}"
OUT="$RESULT_ROOT/$LABEL"
nohup bash "$RUNNER" "$GPU" "$LABEL" "$SPECS" "$OUT" \
  > "$RESULT_ROOT/logs/${LABEL}.launcher.log" 2>&1 < /dev/null &
RUN_PID=$!
printf 'gpu=%s\nrunner_pid=%s\nlabel=%s\noutput=%s\nstarted_at=%s\n' \
  "$GPU" "$RUN_PID" "$LABEL" "$OUT" "$(date --iso-8601=seconds)" > "$QUEUE_ROOT/DISPATCHED.txt"
