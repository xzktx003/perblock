#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="tcap_synth_qwen3_8b_20260921-1012"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
SYNTH_DIR="$PILOT_DIR/tcap_synth"
SELECTION_DIR="$PILOT_DIR/selection"
PROBE="$SYNTH_DIR/probe.json"
CANDIDATE="$SYNTH_DIR/combined"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOG_FILE="$RUN_DIR/continuation.log"

[[ -s "$PROBE" && -s "$CANDIDATE/model.safetensors.index.json" ]]
[[ ! -e "$PILOT_DIR/manifest.json" && ! -e "$SELECTION_DIR" && ! -e "$LOG_FILE" ]]
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
mkdir -p "$PILOT_DIR"

cd "$PROJECT_ROOT"
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$PHYSICAL_GPU" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$PHYSICAL_GPU memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || {
  echo "GPU preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2
  exit 75
}
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

exec > >(tee -a "$LOG_FILE") 2>&1
finish_audit() {
  local exit_code="$?"
  trap - EXIT
  echo "exit_code=$exit_code"
  echo "finish_local=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  exit "$exit_code"
}
trap finish_audit EXIT

python - <<'PY'
import hashlib
import json
from pathlib import Path

pilot = Path("code/research_propagation/results/tcap_synth_qwen3_8b_20260921-1012/pilot")
source = "/data01/datasets/Qwen3-8B"
anchor = str(Path("code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model").resolve())
probe_path = pilot / "tcap_synth/probe.json"
candidate = pilot / "tcap_synth/combined"
probe = json.loads(probe_path.read_text())
blocks = [int(block) for block in probe["selected_blocks"]]
if sorted(blocks) != [8, 29, 33, 34]:
    raise SystemExit(f"frozen TCAP selected set drifted: {blocks}")
audit = probe["audit"]
if sorted(audit.get("materialized_blocks", [])) != sorted(blocks):
    raise SystemExit("materialized blocks do not match selected blocks")
if audit.get("selected_candidate_materialized") is not True:
    raise SystemExit("selected one-step candidate was not audited as materialized")
if probe.get("synthesis_replay_max_abs_gain_delta", float("inf")) > 1e-5:
    raise SystemExit("candidate replay did not reproduce frozen TCAP gains")
if not (candidate / "model.safetensors.index.json").is_file():
    raise SystemExit("materialized candidate has no safetensors index")
payload = {
    "source": source,
    "anchor": anchor,
    "method": "TCAP-Synth-one-step-counterfactual-parent",
    "gate0_probe": str(probe_path.resolve()),
    "gate0_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "selection_frozen_before_CIRS": blocks,
    "lanes": {"tcap_synth": blocks},
    "selection_rule": "strict-positive top-4 of mean train NLL gain minus one fold-dispersion SE; no fallback",
    "candidate_generation": "re-materialize only frozen one-step QDQ candidates; no 50-step parent optimizer",
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"selected_blocks": blocks, "candidate": str(candidate), "manifest": str(pilot / "manifest.json")}, indent=2))
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "continuation=resume after order-only assertion; probe and packed candidate are reused without modification"
echo "physical_gpu=$PHYSICAL_GPU; only_one_visible_gpu=true"

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

SELECTION="$SELECTION_DIR/tcap_synth_selection.json"
python - "$SELECTION" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1]))
print("heldout_accepted_blocks=" + json.dumps(payload["accepted_blocks"]))
PY

FINAL_DIR="$RUN_DIR/final"
mkdir -p "$FINAL_DIR"
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$CANDIDATE" \
  --method TCAP-Synth-W3-G128-candidate \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --output "$FINAL_DIR/candidate_effective_bitwidth.json"

ACCEPTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["accepted_blocks"]))' "$SELECTION")"
if [[ "$ACCEPTED_COUNT" -eq 0 ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no one-step parent; deployment remains exact AutoRound anchor"
  exit 0
fi

FINAL_MODEL="$FINAL_DIR/model"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --selection "$SELECTION" \
  --output-dir "$FINAL_MODEL" \
  --manifest "$FINAL_DIR/composition_manifest.json"

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 \
  --split test \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 \
  --c4-arrow "$C4_ARROW" \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_six_tasks \
  --model "$FINAL_MODEL" \
  --model-key tcap_synth_qwen3_8b \
  --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" \
  --batch-size 8 \
  --dtype bfloat16 \
  --trust-remote-code

python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" \
  --method TCAP-Synth-W3-G128 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"
