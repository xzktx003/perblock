#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID:-rauba_cb_lazytcap_qwen3_14b_20260923-2300}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
RAW_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_14b_gate0_20260923-0830/probe.json"
CLEAN_PROBE="$RUN_DIR/frozen/clean_probe.json"
SELECTOR="$RUN_DIR/frozen/selector.json"
FREEZE="$RUN_DIR/frozen/freeze_manifest.json"
EXACT="$RUN_DIR/exact/probe.json"
CANDIDATE="$RUN_DIR/exact/combined"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$RAW_PROBE" ]]
mkdir -p "$RUN_DIR/frozen" "$RUN_DIR/exact"
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS GPU_USED GPU_UTIL <<< "$GPU_ROW"
[[ "$GPU_USED" -le 4096 && "$GPU_UTIL" -le 5 ]] || {
  echo "GPU preflight failed: gpu=$GPU_ID memory_mib=$GPU_USED util_pct=$GPU_UTIL" >&2
  exit 74
}
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU compute PIDs: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-CB-LazyTCAP; physical_gpu=$GPU_ID; prelaunch_used_mib=$GPU_USED; prelaunch_util_pct=$GPU_UTIL"
echo "selection=UCB/LCB/context-response rank fusion; exact_k=4; expansion=3; shortlist_budget=12"

python - "$RAW_PROBE" "$CLEAN_PROBE" <<'PY'
import json
import sys
from pathlib import Path

raw_path, clean_path = map(Path, sys.argv[1:])
payload = json.loads(raw_path.read_text(encoding="utf-8"))
payload.pop("historical_positive_recall_posthoc", None)
payload["provenance_cleaned_for_selector"] = True
payload["selection_inputs_allowed"] = [
    "scores.score", "scores.standard_error", "scores.modules",
    "train-only block_linear_displacement_gain/residual_norm/cotangent_norm",
]
clean_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

PYTHONPATH="$PROJECT_ROOT/code" python "$PROJECT_ROOT/code/research_propagation/select_confidence_bounded_lazy_tcap.py" \
  --probe "$CLEAN_PROBE" --output "$SELECTOR" --exact-k 4 --expansion 3 \
  --confidence-z 1.96 --optimistic-weight 0.45 --conservative-weight 0.35 \
  --response-weight 0.20 --depth-strata 1

python - "$SELECTOR" "$FREEZE" "$SOURCE" "$ANCHOR" "$CLEAN_PROBE" "$RAW_PROBE" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

selector_path, freeze_path, source, anchor, clean_probe, raw_probe = map(Path, sys.argv[1:])
selector = json.loads(selector_path.read_text(encoding="utf-8"))
blocks = [int(x) for x in selector["selected_blocks"]]
assert len(blocks) == 12 and len(set(blocks)) == 12
assert selector["heldout_or_test_read"] is False
assert selector["selection_split"] == "train"
assert not (freeze_path.parent.parent / "exact" / "combined").exists()
payload = {
    "method": "RAUBA-CB-LazyTCAP",
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "clean_probe": str(clean_probe.resolve()),
    "clean_probe_sha256": hashlib.sha256(clean_probe.read_bytes()).hexdigest(),
    "raw_probe": str(raw_probe.resolve()),
    "raw_probe_sha256": hashlib.sha256(raw_probe.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "frozen_candidate_blocks": sorted(blocks),
    "exact_k": 4,
    "expansion": 3,
    "candidate_exists_at_freeze": False,
    "quality_metrics_read": False,
    "heldout_or_test_read": False,
    "selection_frozen_before_exact_probe": True,
    "selection_rule": selector["formula"],
    "materialization_rule": "only exact selected top-K; do not materialize the frozen shortlist",
    "frozen_at_unix": time.time(),
}
freeze_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"frozen_candidate_blocks": blocks, "selector_sha256": payload["selector_sha256"]}))
PY

BLOCKS="$(python - "$SELECTOR" <<'PY'
import json
import sys
print(",".join(str(x) for x in sorted(json.load(open(sys.argv[1]))["selected_blocks"])))
PY
)"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$EXACT" \
  --segments 4 --blocks "$BLOCKS" --seqlen 2048 --k 4 --bits 3 --group-size 128 \
  --trust-remote-code --materialize-selected-candidate-root "$CANDIDATE"

python - "$EXACT" "$SELECTOR" "$FREEZE" "$CANDIDATE" "$RUN_DIR/result_summary.json" "$RAW_PROBE" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

exact_path, selector_path, freeze_path, candidate, out, raw_probe_path = map(Path, sys.argv[1:])
exact = json.loads(exact_path.read_text(encoding="utf-8"))
selector = json.loads(selector_path.read_text(encoding="utf-8"))
freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
pool = [int(x) for x in selector["selected_blocks"]]
selected = [int(x) for x in exact["selected_blocks"]]
assert set(selected).issubset(set(pool))
assert exact["configuration"]["probed_blocks"] == sorted(pool)
assert exact["audit"].get("selected_candidate_materialized") is True
assert exact["audit"].get("materialized_blocks") == sorted(selected)
assert freeze["candidate_exists_at_freeze"] is False
raw_probe = json.loads(raw_probe_path.read_text(encoding="utf-8"))
payload = {
    "method": "RAUBA-CB-LazyTCAP",
    "source": exact["source"],
    "anchor": exact["anchor"],
    "selector_manifest": str(selector_path.resolve()),
    "selector_manifest_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "freeze_manifest": str(freeze_path.resolve()),
    "freeze_manifest_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
    "exact_probe": str(exact_path.resolve()),
    "exact_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "frozen_candidate_blocks": sorted(pool),
    "exact_selected_blocks": selected,
    "candidate": str(candidate.resolve()),
    "candidate_exists_after_exact": candidate.is_dir(),
    "candidate_exists_at_freeze": freeze["candidate_exists_at_freeze"],
    "cost": {
        "reused_train_probe_seconds": raw_probe.get("timing", {}).get("elapsed_seconds"),
        "exact_probe_seconds": exact.get("cost", {}).get("elapsed_seconds"),
        "total_preparation_seconds": (
            float(raw_probe.get("timing", {}).get("elapsed_seconds", 0.0))
            + float(exact.get("cost", {}).get("elapsed_seconds", 0.0))
        ),
        "exact_probe_blocks": len(pool),
        "materialized_blocks": exact["audit"].get("materialized_blocks"),
        "candidate_checkpoints_written_at_selection": 0,
    },
    "quality_metrics_read": False,
    "recorded_at_unix": time.time(),
}
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
