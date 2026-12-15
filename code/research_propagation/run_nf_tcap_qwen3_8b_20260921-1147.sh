#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID_OVERRIDE:-nf_tcap_qwen3_8b_20260921-1147}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
LANE_DIR="$PILOT_DIR/nf_tcap"
SELECTION_DIR="$PILOT_DIR/selection"
FINAL_DIR="$RUN_DIR/final"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SOURCE="/data01/datasets/Qwen3-8B"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOW_PROBE="$LANE_DIR/low_fidelity_probe.json"
HIGH_PROBE="$LANE_DIR/high_fidelity_probe.json"
CANDIDATE="$LANE_DIR/combined"
LOG_FILE="$RUN_DIR/console.log"

[[ ! -e "$RUN_DIR" ]] || {
  echo "refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 73
}
[[ "$PHYSICAL_GPU" =~ ^[0-9]+$ ]]
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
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
RUNNING_REPO_EXPERIMENTS="$(ps -eo args | rg "$PROJECT_ROOT/code/research_propagation/(run_|continue_).*\.sh|python .*research_propagation\.(probe|select_sparse_pilot|evaluate_)" | rg -v 'rg ' || true)"
[[ -z "$RUNNING_REPO_EXPERIMENTS" ]] || {
  echo "refusing to overlap another repository experiment:" >&2
  echo "$RUNNING_REPO_EXPERIMENTS" >&2
  exit 76
}

mkdir -p "$RUN_DIR" "$LANE_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
finish_audit() {
  local exit_code="$?"
  trap - EXIT
  echo "exit_code=$exit_code"
  echo "finish_local=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  exit "$exit_code"
}
trap finish_audit EXIT

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=NF-TCAP nested-fidelity counterfactual screening"
echo "physical_gpu=$PHYSICAL_GPU; only_one_visible_gpu=true; low=1-fold/all-blocks; high=4-fold/top-8"
echo "protocol=$PROJECT_ROOT/report/nf_tcap_qwen3_8b_protocol_20260921-1147.md"
if [[ -s "$PROJECT_ROOT/report/nf_tcap_qwen3_8b_replay_amendment_20260921-1208.md" ]]; then
  echo "protocol_amendment=$PROJECT_ROOT/report/nf_tcap_qwen3_8b_replay_amendment_20260921-1208.md"
fi

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$LOW_PROBE" \
  --segments 1 \
  --seqlen 2048 \
  --k 8 \
  --allow-nonpositive-topk \
  --trust-remote-code

SHORTLIST_CSV="$(python - "$LOW_PROBE" "$LANE_DIR/shortlist.json" <<'PY'
import json, sys
from pathlib import Path
probe_path, shortlist_path = map(Path, sys.argv[1:3])
probe = json.loads(probe_path.read_text())
ranked = probe["selected_blocks"]
if len(ranked) != 8 or len(set(ranked)) != 8:
    raise SystemExit(f"low-fidelity stage did not produce exactly 8 unique blocks: {ranked}")
payload = {
    "method": "NF-TCAP",
    "selection_rule": "one-fold low-fidelity train suffix gain; top-8 irrespective of sign; ties by block index",
    "ranked_shortlist": ranked,
    "probe_sha256": __import__("hashlib").sha256(probe_path.read_bytes()).hexdigest(),
    "frozen_before_high_fidelity_and_heldout": True,
}
shortlist_path.write_text(json.dumps(payload, indent=2) + "\n")
print(",".join(str(block) for block in sorted(ranked)))
PY
)"
echo "frozen_low_fidelity_shortlist_blocks=$SHORTLIST_CSV"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$HIGH_PROBE" \
  --segments 4 \
  --blocks "$SHORTLIST_CSV" \
  --seqlen 2048 \
  --k 4 \
  --trust-remote-code \
  --materialize-selected-candidate-root "$CANDIDATE"

python - "$PILOT_DIR" "$SOURCE" "$ANCHOR" "$LOW_PROBE" "$HIGH_PROBE" "$CANDIDATE" <<'PY'
import hashlib, json, sys
from pathlib import Path
pilot, source, anchor, low_path, high_path, candidate = sys.argv[1:]
pilot = Path(pilot)
low_path, high_path, candidate = Path(low_path), Path(high_path), Path(candidate)
low, high = json.loads(low_path.read_text()), json.loads(high_path.read_text())
shortlist = low["selected_blocks"]
if set(shortlist) != set(high["configuration"]["probed_blocks"]):
    raise SystemExit("high-fidelity block subset differs from the frozen low-fidelity shortlist")
blocks = high["selected_blocks"]
audit = high["audit"]
if not blocks:
    print("no_strict_positive_high_fidelity_candidate=true; CIRS and quality evaluation skipped")
    raise SystemExit(0)
if audit.get("materialized_blocks") != blocks or audit.get("selected_candidate_materialized") is not True:
    raise SystemExit("only the high-fidelity selected candidates may be materialized")
if high.get("synthesis_replay_max_abs_gain_delta", float("inf")) > 1e-5:
    raise SystemExit("selected candidate replay did not reproduce its high-fidelity gains")
if not (candidate / "model.safetensors.index.json").is_file():
    raise SystemExit("materialized high-fidelity candidate has no safetensors index")
payload = {
    "source": source,
    "anchor": anchor,
    "method": "NF-TCAP-nested-fidelity-counterfactual-acquisition",
    "low_fidelity_probe": str(low_path.resolve()),
    "low_fidelity_probe_sha256": hashlib.sha256(low_path.read_bytes()).hexdigest(),
    "frozen_shortlist_ranked": shortlist,
    "high_fidelity_probe": str(high_path.resolve()),
    "high_fidelity_probe_sha256": hashlib.sha256(high_path.read_bytes()).hexdigest(),
    "selection_frozen_before_CIRS": blocks,
    "lanes": {"nf_tcap": blocks},
    "selection_rule": "low-fidelity top-8 after one source/task fold, then strict-positive top-4 by four-fold mean NLL gain minus one SE",
    "candidate_generation": "one-step QDQ state; low-fidelity shortlist is regenerated at four-fold fidelity before deployment; no 50-step parent optimizer",
    "screening_observed_previous_development_results": True,
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"shortlist": shortlist, "selected_blocks": blocks, "manifest": str(pilot / "manifest.json")}, indent=2))
PY

if [[ ! -s "$PILOT_DIR/manifest.json" ]]; then
  echo "cirs_skipped=true; reason=no high-fidelity strict-positive candidate"
  exit 0
fi

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

SELECTION="$SELECTION_DIR/nf_tcap_selection.json"
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$CANDIDATE" \
  --method NF-TCAP-W3-G128-candidate \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --output "$LANE_DIR/candidate_effective_bitwidth.json"

ACCEPTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["accepted_blocks"]))' "$SELECTION")"
if [[ "$ACCEPTED_COUNT" -eq 0 ]]; then
  echo "quality_evaluation=skipped; reason=CIRS accepted no one-step parent; deployment remains exact AutoRound anchor"
  exit 0
fi

mkdir -p "$FINAL_DIR"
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
  --dataset wikitext2 --split test --seqlen 2048 --dtype bfloat16
python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 --seqlen 2048 --dtype bfloat16
python -u -m research_propagation.evaluate_six_tasks \
  --model "$FINAL_MODEL" \
  --model-key nf_tcap_qwen3_8b \
  --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" \
  --batch-size 8 --dtype bfloat16 --trust-remote-code
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" \
  --method NF-TCAP-W3-G128 \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"
