#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SOURCE_RUN_ID="${SOURCE_RUN_ID:-rauba_cb_lazytcap_qwen3_14b_20260923-2300}"
RUN_ID="${RUN_ID:-rauba_cb_lazytcap_qwen3_14b_quality_20260923-2310}"
SOURCE_RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$SOURCE_RUN_ID"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
QUALITY_DIR="$RUN_DIR/quality"
PILOT_DIR="$QUALITY_DIR/pilot"
SELECTION_DIR="$QUALITY_DIR/cirs_selection"
FINAL_DIR="$QUALITY_DIR/final"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
CANDIDATE="$SOURCE_RUN_DIR/exact/combined"
EXACT="$SOURCE_RUN_DIR/exact/probe.json"
FREEZE="$SOURCE_RUN_DIR/frozen/freeze_manifest.json"
SELECTOR="$SOURCE_RUN_DIR/frozen/selector.json"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"

[[ -s "$EXACT" && -s "$FREEZE" && -s "$SELECTOR" && -d "$CANDIDATE" ]]
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]
[[ ! -e "$QUALITY_DIR" ]] || { echo "refusing to reuse $QUALITY_DIR" >&2; exit 73; }
mkdir -p "$PILOT_DIR/cb_lazytcap"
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
echo "experiment=RAUBA-CB-LazyTCAP-Qwen3-14B-quality; physical_gpu=$GPU_ID; prelaunch_used_mib=$GPU_USED; prelaunch_util_pct=$GPU_UTIL"

python - "$EXACT" "$FREEZE" "$SELECTOR" "$PILOT_DIR/manifest.json" "$PILOT_DIR/cb_lazytcap/combined" "$CANDIDATE" "$ANCHOR" "$SOURCE" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

exact_path, freeze_path, selector_path, manifest_path, link_path, candidate, anchor, source = map(Path, sys.argv[1:])
exact = json.loads(exact_path.read_text(encoding="utf-8"))
freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
selector = json.loads(selector_path.read_text(encoding="utf-8"))
frozen_blocks = [int(x) for x in freeze["frozen_candidate_blocks"]]
selected = [int(x) for x in exact["selected_blocks"]]
assert selected and len(set(selected)) == len(selected)
assert set(selected).issubset(set(frozen_blocks))
assert freeze["candidate_exists_at_freeze"] is False
assert freeze["selection_frozen_before_exact_probe"] is True
assert freeze["quality_metrics_read"] is False
assert freeze["heldout_or_test_read"] is False
assert selector["heldout_or_test_read"] is False
assert selector["selection_split"] == "train"
assert exact["configuration"]["probed_blocks"] == sorted(frozen_blocks)
assert exact["audit"].get("selected_candidate_materialized") is True
assert exact["audit"].get("materialized_blocks") == sorted(selected)
assert candidate.is_dir()
if link_path.exists() or link_path.is_symlink():
    raise SystemExit(f"refusing to overwrite {link_path}")
os.symlink(os.path.relpath(candidate.resolve(), link_path.parent), link_path)
payload = {
    "method": "RAUBA-CB-LazyTCAP-Qwen3-14B-CIRS-quality",
    "source": str(source.resolve()),
    "anchor": str(anchor.resolve()),
    "lanes": {"cb_lazytcap": selected},
    "source_run_exact_probe": str(exact_path.resolve()),
    "source_run_exact_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "source_run_freeze_manifest": str(freeze_path.resolve()),
    "source_run_freeze_manifest_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
    "source_run_selector": str(selector_path.resolve()),
    "source_run_selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "candidate": str(candidate.resolve()),
    "candidate_exists_at_quality_start": True,
    "candidate_exists_at_source_freeze": False,
    "frozen_candidate_blocks": frozen_blocks,
    "exact_selected_blocks": selected,
    "selection_frozen_before_quality": True,
    "quality_metrics_used_for_selection": False,
    "heldout_or_test_read_during_selection": False,
    "historical_quality_reuse": False,
}
manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution --confidence-delta 0.05

ACCEPTED="$(python - "$SELECTION_DIR/cb_lazytcap_selection.json" <<'PY'
import json
import sys
print(",".join(str(x) for x in json.load(open(sys.argv[1])).get("accepted_blocks", [])))
PY
)"
echo "cirs_accepted_blocks=$ACCEPTED"
if [[ -z "$ACCEPTED" ]]; then
  python - "$RUN_DIR/result_summary.json" "$PILOT_DIR/manifest.json" "$SELECTION_DIR/cb_lazytcap_selection.json" <<'PY'
import json
import sys
import time
from pathlib import Path

summary_path, pilot_manifest, selection_path = map(Path, sys.argv[1:])
payload = {
    "method": "RAUBA-CB-LazyTCAP-Qwen3-14B-quality",
    "status": "stopped_after_cirs_rejection",
    "pilot_manifest": str(pilot_manifest.resolve()),
    "selection": str(selection_path.resolve()),
    "accepted_blocks": [],
    "quality_metrics_run": False,
    "historical_quality_reuse": False,
    "recorded_at_unix": time.time(),
}
summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY
  date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
  exit 0
fi

mkdir -p "$FINAL_DIR"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" \
  --selection "$SELECTION_DIR/cb_lazytcap_selection.json" \
  --output-dir "$FINAL_DIR/model" --manifest "$FINAL_DIR/composition_manifest.json"
python -u code/research_propagation/evaluate_ppl.py \
  --model "$FINAL_DIR/model" --output "$FINAL_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 --split test --seqlen 2048 --device cuda:0 --dtype bfloat16
python -u code/research_propagation/evaluate_ppl.py \
  --model "$FINAL_DIR/model" --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 --c4-arrow "$C4_ARROW" --split validation --max-samples 128 \
  --seqlen 2048 --device cuda:0 --dtype bfloat16
python -u code/research_propagation/evaluate_six_tasks.py \
  --model "$FINAL_DIR/model" --model-key rauba_cb_lazytcap_qwen3_14b \
  --output "$FINAL_DIR/six_tasks_full.json" --samples-dir "$FINAL_DIR/samples" \
  --device cuda:0 --batch-size 8 --dtype bfloat16 --trust-remote-code
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" --packed-model "$FINAL_DIR/model" \
  --method RAUBA-CB-LazyTCAP-Qwen3-14B-W3 --bits 3 --group-size 128 \
  --scale-bits 16 --zero-bits 3 --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"

python - "$RUN_DIR/result_summary.json" "$PILOT_DIR/manifest.json" "$SELECTION_DIR/cb_lazytcap_selection.json" "$FINAL_DIR" <<'PY'
import json
import sys
import time
from pathlib import Path

summary_path, pilot_manifest, selection_path, final_dir = map(Path, sys.argv[1:])
selection = json.loads(selection_path.read_text(encoding="utf-8"))
wiki = json.loads((final_dir / "wikitext2_ppl_full.json").read_text(encoding="utf-8"))
c4 = json.loads((final_dir / "c4_ppl_128x2048.json").read_text(encoding="utf-8"))
six = json.loads((final_dir / "six_tasks_full.json").read_text(encoding="utf-8"))
bits = json.loads((final_dir / "effective_bitwidth.json").read_text(encoding="utf-8"))
payload = {
    "method": "RAUBA-CB-LazyTCAP-Qwen3-14B-quality",
    "status": "complete",
    "pilot_manifest": str(pilot_manifest.resolve()),
    "selection": str(selection_path.resolve()),
    "accepted_blocks": [int(x) for x in selection.get("accepted_blocks", [])],
    "quality_metrics_run": True,
    "historical_quality_reuse": False,
    "wikitext2_ppl": wiki["perplexity"],
    "c4_ppl_128x2048": c4["perplexity"],
    "six_task_macro": six["macro_average_accuracy"],
    "effective_average_bits": bits["packed_checkpoint"]["effective_average_bits"],
    "final_dir": str(final_dir.resolve()),
    "recorded_at_unix": time.time(),
}
summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY

date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
