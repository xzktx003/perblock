#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID:-rauba_budgeted_coverage_tcap_qwen3_14b_20260923-1945}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
RAW_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_directional_qwen3_14b_20260923-1835/probe.json"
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
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS" '$1 == bus {print $2}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU has compute pids: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-BMC-TCAP-Qwen3-14B; physical_gpu=$GPU_ID; prelaunch_used_mib=$GPU_USED; prelaunch_util_pct=$GPU_UTIL"

python - "$RAW_PROBE" "$CLEAN_PROBE" <<'PY'
import json
import sys
from pathlib import Path

raw_path, clean_path = map(Path, sys.argv[1:])
payload = json.loads(raw_path.read_text(encoding="utf-8"))

def drop_historical_fields(value):
    if isinstance(value, dict):
        return {
            key: drop_historical_fields(child)
            for key, child in value.items()
            if "historical" not in str(key).lower()
        }
    if isinstance(value, list):
        return [drop_historical_fields(child) for child in value]
    return value

payload = drop_historical_fields(payload)
payload["provenance_cleaned_for_selector"] = True
payload["selection_inputs_allowed"] = [
    "scores",
    "controls",
    "train-only block_linear_displacement_gain/residual_norm/cotangent_norm",
    "train-only directional event estimates and signatures",
]
clean_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

PYTHONPATH="$PROJECT_ROOT/code" python "$PROJECT_ROOT/code/research_propagation/select_budgeted_coverage_router.py" \
  --probe "$CLEAN_PROBE" --output "$SELECTOR" --budget 20 --depth-strata 4

python - "$SELECTOR" "$FREEZE" "$SOURCE" "$ANCHOR" "$CLEAN_PROBE" "$RAW_PROBE" "$CANDIDATE" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

selector_path, freeze_path, source, anchor, clean_probe, raw_probe, candidate = map(Path, sys.argv[1:])
selector = json.loads(selector_path.read_text(encoding="utf-8"))
bmc_order = [int(x) for x in selector["selected_blocks"]]
blocks = sorted(bmc_order)
assert len(blocks) == 20 and len(set(blocks)) == 20
assert selector["heldout_or_test_read"] is False
assert selector["selection_split"] == "train"
assert not candidate.exists()
payload = {
    "method": "RAUBA-BMC-TCAP-Qwen3-14B",
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "clean_probe": str(clean_probe.resolve()),
    "clean_probe_sha256": hashlib.sha256(clean_probe.read_bytes()).hexdigest(),
    "raw_probe": str(raw_probe.resolve()),
    "raw_probe_sha256": hashlib.sha256(raw_probe.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "bmc_selected_order": bmc_order,
    "frozen_candidate_blocks": blocks,
    "budget": len(blocks),
    "candidate_exists_at_freeze": False,
    "quality_metrics_read": False,
    "heldout_or_test_read": False,
    "selection_frozen_before_exact_probe": True,
    "exact_tcap_blocks_are_sorted": True,
    "selection_rule": selector["formula"],
    "frozen_at_unix": time.time(),
}
freeze_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"frozen_candidate_blocks": blocks, "bmc_selected_order": bmc_order, "selector_sha256": payload["selector_sha256"]}))
PY

BLOCKS="$(python - "$FREEZE" <<'PY'
import json
import sys
print(",".join(str(x) for x in json.load(open(sys.argv[1]))["frozen_candidate_blocks"]))
PY
)"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$EXACT" \
  --segments 4 --blocks "$BLOCKS" --seqlen 2048 --k 4 --bits 3 --group-size 128 \
  --trust-remote-code --materialize-selected-candidate-root "$CANDIDATE" \
  --materialize-blocks "$BLOCKS"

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
pool = [int(x) for x in freeze["frozen_candidate_blocks"]]
selected = [int(x) for x in exact["selected_blocks"]]
assert set(selected).issubset(set(pool))
assert exact["configuration"]["probed_blocks"] == pool
assert exact["audit"].get("selected_candidate_materialized") is True
assert exact["audit"].get("materialized_blocks") == pool
assert freeze["candidate_exists_at_freeze"] is False
raw_probe = json.loads(raw_probe_path.read_text(encoding="utf-8"))
historical = [36, 32, 38, 15]
payload = {
    "method": "RAUBA-BMC-TCAP-Qwen3-14B",
    "source": exact["source"],
    "anchor": exact["anchor"],
    "selector_manifest": str(selector_path.resolve()),
    "selector_manifest_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "freeze_manifest": str(freeze_path.resolve()),
    "freeze_manifest_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
    "exact_probe": str(exact_path.resolve()),
    "exact_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "bmc_selected_order": [int(x) for x in selector["selected_blocks"]],
    "frozen_candidate_blocks": pool,
    "exact_selected_blocks": selected,
    "candidate": str(candidate.resolve()),
    "candidate_exists_after_exact": candidate.is_dir(),
    "candidate_exists_at_freeze": freeze["candidate_exists_at_freeze"],
    "cost": {
        "reused_train_probe_seconds": raw_probe.get("timing", {}).get("elapsed_seconds"),
        "exact_probe_seconds": exact.get("cost", {}).get("elapsed_seconds"),
        "exact_probe_blocks": len(pool),
        "materialized_blocks": exact["audit"].get("materialized_blocks"),
    },
    "historical_tcap_top4_posthoc": historical,
    "historical_top4_recall_posthoc": len(set(pool).intersection(historical)) / 4.0,
    "exact_matches_historical_top4_posthoc": selected == historical,
    "quality_metrics_read": False,
    "recorded_at_unix": time.time(),
}
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
