#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="rauba_dcep_union_tcap_qwen3_14b_20260923-1840"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
DCEP_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_directional_qwen3_14b_20260923-1835/probe.json"
GPU_ID="${PHYSICAL_GPU:-0}"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$DCEP_PROBE" && -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" ]]
mkdir -p "$RUN_DIR/frozen" "$RUN_DIR/exact"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$ROW" ]]
IFS=',' read -r BUS USED UTIL <<< "$ROW"
[[ "$USED" -le 4096 && "$UTIL" -le 5 ]] || { echo "GPU not idle: $USED MiB/$UTIL%" >&2; exit 74; }
PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$BUS" '$1 == bus {print $2}' || true)"
[[ -z "$PIDS" ]] || { echo "GPU has compute pids: $PIDS" >&2; exit 75; }
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=RAUBA-DCEP-Union-TCAP; physical_gpu=$GPU_ID; prelaunch_used_mib=$USED; prelaunch_util_pct=$UTIL"

python - "$DCEP_PROBE" "$RUN_DIR/frozen/clean_probe.json" "$RUN_DIR/frozen/selector.json" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib, json, sys, time
from pathlib import Path

probe_path, clean_path, selector_path, source, anchor = map(Path, sys.argv[1:])
raw = json.loads(probe_path.read_text(encoding="utf-8"))
raw.pop("historical_positive_recall_posthoc", None)
raw["provenance_cleaned_for_selector"] = True
raw["selection_inputs_allowed"] = ["scores", "controls"]
clean_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
scores = raw["scores"]
top15 = [int(row["block"]) for row in sorted(scores, key=lambda row: (-float(row["score"]), int(row["block"])))[:15]]
controls = {str(name): [int(block) for block in values] for name, values in raw["controls"].items()}
union = set(top15)
for values in controls.values():
    union.update(values)
selected = sorted(union)
if len(selected) != 20:
    raise SystemExit(f"pre-registered union expected 20 unique blocks, got {len(selected)}: {selected}")
payload = {
    "method": "RAUBA-DCEP-Union-TCAP",
    "frozen_at_unix": time.time(),
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "clean_probe": str(clean_path.resolve()),
    "clean_probe_sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
    "dcep_probe_original": str(probe_path.resolve()),
    "dcep_probe_original_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "dcep_top15_by_signed_score": top15,
    "control_lanes": controls,
    "frozen_candidate_blocks": selected,
    "candidate_exists_at_freeze": False,
    "candidate_root": None,
    "heldout_or_test_read": False,
    "quality_metrics_read": False,
    "selection_rule": "top15 train-only DCEP signed score union signed-linear/local-error/RIUB train-only top6",
}
selector_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
payload["selector_manifest_sha256"] = hashlib.sha256(selector_path.read_bytes()).hexdigest()
selector_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps({"frozen_candidate_blocks": selected, "dcep_top15": top15, "controls": controls}, indent=2))
PY

python - "$RUN_DIR/frozen/selector.json" "$RUN_DIR/frozen/preflight.json" "$SOURCE" "$ANCHOR" <<'PY'
import hashlib, json, sys
from pathlib import Path
selector_path, out, source, anchor = map(Path, sys.argv[1:])
selector = json.loads(selector_path.read_text(encoding="utf-8"))
assert selector["candidate_exists_at_freeze"] is False
assert selector["candidate_root"] is None
assert selector["source"] == str(source.resolve())
assert selector["anchor"] == str(anchor.resolve())
assert selector["quality_metrics_read"] is False
payload = {
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "candidate_exists_at_stage_start": out.parent.joinpath("combined").exists(),
    "frozen_candidate_blocks": selector["frozen_candidate_blocks"],
}
out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("frozen_union_verified=" + json.dumps(selector["frozen_candidate_blocks"]))
PY

BLOCKS="$(python - "$RUN_DIR/frozen/selector.json" <<'PY'
import json, sys
print(",".join(str(x) for x in json.load(open(sys.argv[1]))["frozen_candidate_blocks"]))
PY
)"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$RUN_DIR/exact/probe.json" \
  --segments 4 --blocks "$BLOCKS" --seqlen 2048 --k 4 --bits 3 --group-size 128 \
  --trust-remote-code --materialize-selected-candidate-root "$RUN_DIR/exact/combined"

python - "$RUN_DIR/frozen/selector.json" "$RUN_DIR/frozen/preflight.json" "$RUN_DIR/exact/probe.json" "$RUN_DIR/exact/combined" "$RUN_DIR/result_summary.json" <<'PY'
import hashlib, json, sys, time
from pathlib import Path

selector_path, preflight_path, exact_path, candidate, out = map(Path, sys.argv[1:])
selector = json.loads(selector_path.read_text(encoding="utf-8"))
preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
exact = json.loads(exact_path.read_text(encoding="utf-8"))
pool = set(selector["frozen_candidate_blocks"])
selected = [int(x) for x in exact["selected_blocks"]]
if not set(selected).issubset(pool):
    raise SystemExit(f"exact selected blocks escape frozen pool: {selected}")
if not exact["audit"].get("selected_candidate_materialized"):
    raise SystemExit("selected candidate not materialized")
historical = [36, 32, 38, 15]
dcep = json.load(open(selector["dcep_probe_original"]))
payload = {
    "method": "RAUBA-DCEP-Union-TCAP",
    "source": exact["source"], "anchor": exact["anchor"],
    "selector_manifest": str(selector_path.resolve()),
    "selector_manifest_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "preflight": str(preflight_path.resolve()),
    "exact_probe": str(exact_path.resolve()),
    "exact_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "frozen_candidate_blocks": sorted(pool), "exact_selected_blocks": selected,
    "candidate": str(candidate.resolve()), "candidate_exists_after_exact": candidate.is_dir(),
    "candidate_exists_at_freeze": selector["candidate_exists_at_freeze"],
    "cost": {
        "dcep_probe_elapsed_seconds": dcep["timing"]["elapsed_seconds"],
        "exact_probe_elapsed_seconds": exact["cost"]["elapsed_seconds"],
        "total_probe_and_materialization_seconds": dcep["timing"]["elapsed_seconds"] + exact["cost"]["elapsed_seconds"],
        "exact_probed_blocks": len(pool),
        "exact_materialized_blocks": exact["audit"].get("materialized_blocks"),
    },
    "historical_tcap_top4_posthoc": historical,
    "historical_top4_recall_posthoc": len(pool.intersection(historical)) / 4.0,
    "exact_matches_historical_top4_posthoc": selected == historical,
    "quality_metrics_read": False,
    "recorded_at_unix": time.time(),
}
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
