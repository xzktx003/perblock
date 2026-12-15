#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="rauba_linearized_suffix_prefilter_qwen3_14b_20260923-1820"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
STAGE_A="$RUN_DIR/stage_a_linearized"
STAGE_B="$RUN_DIR/stage_b_exact"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
ANCHOR="$ANCHOR_ROOT/model"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"
LOG_FILE="$RUN_DIR/console.log"

finish_audit() {
  local code="$?"
  trap - EXIT
  echo "exit_code=$code"
  echo "finish_local=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  exit "$code"
}

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
mkdir -p "$STAGE_A" "$STAGE_B"
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT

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
[[ -z "$GPU_COMPUTE_PIDS" ]] || { echo "GPU compute PIDs: $GPU_COMPUTE_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-LSIS linearized suffix prefilter"
echo "physical_gpu=$PHYSICAL_GPU; prelaunch_used_mib=$GPU_USED_MIB; prelaunch_util_pct=$GPU_UTIL_PCT"
echo "source=$SOURCE"
echo "anchor=$ANCHOR"
echo "stage_a=segments1 all40 linearized k10"
echo "stage_b=segments4 frozen-shortlist exact k4"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$STAGE_A/probe.json" \
  --segments 1 \
  --seqlen 2048 \
  --k 10 \
  --bits 3 \
  --group-size 128 \
  --allow-nonpositive-topk \
  --linearized-suffix \
  --trust-remote-code

python - "$STAGE_A/probe.json" "$RUN_DIR/frozen_shortlist.json" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib, json, sys, time
from pathlib import Path

probe_path, frozen_path, source, anchor = map(Path, sys.argv[1:])
probe = json.loads(probe_path.read_text(encoding="utf-8"))
selected = [int(x) for x in probe["selected_blocks"]]
if len(selected) != 10 or len(set(selected)) != 10:
    raise SystemExit(f"expected exactly ten Stage-A blocks, got {selected}")
if not probe["configuration"].get("linearized_suffix_used_for_selection"):
    raise SystemExit("Stage-A did not use linearized suffix")
if probe["audit"].get("selection_probe_suffix_replays") != 0:
    raise SystemExit("Stage-A unexpectedly performed exact suffix replay")
payload = {
    "frozen_at_unix": time.time(),
    "selected_blocks": selected,
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "stage_a_probe": str(probe_path.resolve()),
    "stage_a_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "candidate_exists_at_freeze": False,
    "candidate_root": None,
    "heldout_or_test_read": False,
    "selection_rule": "top-10 one-fold linearized suffix score; fixed before exact Stage-B candidate generation",
    "input_hashes": probe["input_hashes"],
    "provenance": {
        "historical_positive_recall_posthoc": False,
        "quality_metrics_read": False,
        "validation_or_test_input": None,
        "candidate_checkpoints_read": False,
    },
}
frozen_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"frozen_shortlist": selected, "manifest": str(frozen_path)}, indent=2))
PY

python - "$RUN_DIR/frozen_shortlist.json" "$STAGE_B" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib, json, sys
from pathlib import Path
frozen_path, stage_b, source, anchor = map(Path, sys.argv[1:])
frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
assert frozen["candidate_exists_at_freeze"] is False
assert frozen["candidate_root"] is None
assert frozen["source"] == str(source.resolve())
assert frozen["anchor"] == str(anchor.resolve())
assert len(frozen["selected_blocks"]) == 10
stage_b.joinpath("preflight_frozen_shortlist.json").write_text(
    json.dumps({
        "frozen": frozen,
        "frozen_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
        "candidate_exists_at_stage_b_start": stage_b.joinpath("combined").exists(),
    }, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print("frozen_shortlist_verified=" + json.dumps(frozen["selected_blocks"]))
PY

SHORTLIST="$(python - "$RUN_DIR/frozen_shortlist.json" <<'PY'
import json, sys
print(",".join(str(int(x)) for x in sorted(json.load(open(sys.argv[1]))["selected_blocks"])))
PY
)"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$STAGE_B/probe.json" \
  --segments 4 \
  --blocks "$SHORTLIST" \
  --seqlen 2048 \
  --k 4 \
  --bits 3 \
  --group-size 128 \
  --trust-remote-code \
  --materialize-selected-candidate-root "$STAGE_B/combined"

python - "$RUN_DIR/frozen_shortlist.json" "$STAGE_A/probe.json" "$STAGE_B/probe.json" "$STAGE_B/combined" > "$RUN_DIR/selection_summary.json" <<'PY'
import hashlib, json, sys, time
from pathlib import Path
frozen_path, stage_a_path, stage_b_path, candidate = map(Path, sys.argv[1:])
frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
stage_a = json.loads(stage_a_path.read_text(encoding="utf-8"))
stage_b = json.loads(stage_b_path.read_text(encoding="utf-8"))
shortlist = [int(x) for x in frozen["selected_blocks"]]
selected = [int(x) for x in stage_b["selected_blocks"]]
if any(block not in shortlist for block in selected):
    raise SystemExit(f"Stage-B selected block outside frozen shortlist: {selected}")
if stage_b["configuration"].get("linearized_suffix_used_for_selection"):
    raise SystemExit("Stage-B unexpectedly used linearized suffix")
if not stage_b["audit"].get("selected_candidate_materialized"):
    raise SystemExit("Stage-B did not materialize selected candidate")
payload = {
    "method": "RAUBA-LSIS-linearized-prefilter-then-exact-TCAP",
    "source": stage_b["source"],
    "anchor": stage_b["anchor"],
    "stage_a_probe": str(stage_a_path.resolve()),
    "stage_a_probe_sha256": hashlib.sha256(stage_a_path.read_bytes()).hexdigest(),
    "stage_b_probe": str(stage_b_path.resolve()),
    "stage_b_probe_sha256": hashlib.sha256(stage_b_path.read_bytes()).hexdigest(),
    "frozen_shortlist_manifest": str(frozen_path.resolve()),
    "frozen_shortlist_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
    "shortlist": shortlist,
    "selected_blocks": selected,
    "candidate": str(candidate.resolve()),
    "candidate_exists_after_stage_b": candidate.is_dir(),
    "cost": {
        "stage_a_elapsed_seconds": stage_a["cost"]["elapsed_seconds"],
        "stage_b_elapsed_seconds": stage_b["cost"]["elapsed_seconds"],
        "total_elapsed_seconds": stage_a["cost"]["elapsed_seconds"] + stage_b["cost"]["elapsed_seconds"],
        "stage_a_linearized_suffix_replays": stage_a["audit"].get("selection_probe_suffix_replays"),
        "stage_b_exact_suffix_replays": stage_b["audit"].get("selection_probe_suffix_replays"),
        "stage_b_materialized_blocks": stage_b["audit"].get("materialized_blocks"),
    },
    "historical_tcap_top4": [36, 32, 38, 15],
    "historical_top4_recall": len(set([36, 32, 38, 15]) & set(shortlist)) / 4.0,
    "stage_b_matches_historical_top4": selected == [36, 32, 38, 15],
    "frozen_before_stage_b_candidate": frozen["candidate_exists_at_freeze"] is False,
    "recorded_at_unix": time.time(),
}
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

echo "result_summary=$RUN_DIR/selection_summary.json"
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
