#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_bir_qwen3_14b_matched6_risk_20260923-1530"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
DCEP_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_qwen3_14b_ids_matched5_risk_20260923-1400/probe.json"
IDS_SELECTOR="$PROJECT_ROOT/code/research_propagation/results/dcep_qwen3_14b_ids_lambda1_matched5_risk_20260923-1500/dcep_ids_selector.json"
TRANSPORT_SELECTOR="$PROJECT_ROOT/code/research_propagation/results/dcep_qwen3_14b_matched5_transport_risk_20260923-1320/dcep_transport_selector.json"
REPORT="$PROJECT_ROOT/report/dcep_bir_qwen3_14b_matched6_risk_result_20260923-1530.md"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" && -s "$DCEP_PROBE" && -s "$IDS_SELECTOR" && -s "$TRANSPORT_SELECTOR" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' -v gpu="$GPU_ID" '$1 == gpu {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || { echo "GPU preflight failed" >&2; exit 74; }
GPU_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_PIDS" ]] || { echo "GPU preflight found compute PIDs: $GPU_PIDS" >&2; exit 75; }
python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected one visible GPU, got {torch.cuda.device_count()}")
PY

PROBE_START="$(python - <<'PY'
import time
print(time.perf_counter())
PY
)"
python -u "$PROJECT_ROOT/code/research_propagation/probe_block_interaction_router.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$RUN_DIR/bir_probe.json" \
  --segments 4 --seqlen 2048 --budget 6 --strata 4 --projections 4 \
  --min-projections 2 --required-jaccard 1.0 --required-rounds 2 \
  --curvature-weight 0.5 --hash-seed 20260923 --cost-gate-seconds 1800 \
  --task-config wikitext-2-raw-v1 --task-split train >"$RUN_DIR/bir_probe.log" 2>&1
PROBE_ELAPSED="$(python - "$PROBE_START" <<'PY'
import sys
import time
print(time.perf_counter() - float(sys.argv[1]))
PY
)"

python -u "$PROJECT_ROOT/code/research_propagation/select_dcep_bir.py" \
  --dcep-probe "$DCEP_PROBE" --bir-probe "$RUN_DIR/bir_probe.json" \
  --output "$RUN_DIR/dcep_bir_selector.json" --k 6 --shortlist-multiplier 2 \
  --interaction-lambda 0.25 --quality-floor-gap 0.15

python - "$DCEP_PROBE" "$RUN_DIR/bir_probe.json" "$RUN_DIR/dcep_bir_selector.json" "$IDS_SELECTOR" "$TRANSPORT_SELECTOR" "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path

dcep_path, bir_path, hybrid_path, ids_path, transport_path, run_dir = map(Path, sys.argv[1:])
dcep = json.loads(dcep_path.read_text())
bir = json.loads(bir_path.read_text())
hybrid = json.loads(hybrid_path.read_text())
ids = json.loads(ids_path.read_text())
transport = json.loads(transport_path.read_text())
controls = dcep["controls"]
lanes = {
    "dcep_sketch": [int(x) for x in dcep["selected_blocks"]],
    "bir_only": [int(x) for x in bir["selected_blocks"]],
    "dcep_bir": [int(x) for x in hybrid["selected_blocks"]],
    "dcep_ids": [int(x) for x in ids["selected_blocks"]],
    "dcep_transport": [int(x) for x in transport["selected_blocks"]],
    "signed_linear": [int(x) for x in controls["signed_linear"]],
    "local_error": [int(x) for x in controls["local_error"]],
    "riub_proxy": [int(x) for x in controls["riub_proxy"]],
}
if any(len(values) != 6 or len(set(values)) != 6 for values in lanes.values()):
    raise SystemExit(f"invalid lane cardinality: {lanes}")
union = sorted({block for values in lanes.values() for block in values})
(run_dir / "lanes.json").write_text(json.dumps(lanes, indent=2) + "\n")
(run_dir / "train_blocks.txt").write_text(",".join(str(x) for x in union) + "\n")
print(json.dumps({"lanes": lanes, "union": union}, indent=2))
PY
LANES_JSON="$(cat "$RUN_DIR/lanes.json")"
TRAIN_BLOCKS="$(cat "$RUN_DIR/train_blocks.txt")"

python "$PROJECT_ROOT/code/research_propagation/freeze_multi_selection_manifest.py" \
  --run-dir "$RUN_DIR" --source "$SOURCE" --anchor "$ANCHOR" --probe "$DCEP_PROBE" \
  --bir-probe "$RUN_DIR/bir_probe.json" --dcep-bir-selector "$RUN_DIR/dcep_bir_selector.json" \
  --ids-selector "$IDS_SELECTOR" --transport-selector "$TRANSPORT_SELECTOR" \
  --lanes "$LANES_JSON" --gpu "$GPU_ID" --gpu-bus "$GPU_BUS_ID" \
  --gpu-memory-mib "$GPU_USED_MIB" --gpu-utilization-pct "$GPU_UTIL_PCT"
python - "$RUN_DIR" "$TRAIN_BLOCKS" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
expected = [int(x) for x in sys.argv[2].split(",") if x]
actual = json.loads((run_dir / "manifest.json").read_text())["union_blocks"]
if actual != expected:
    raise SystemExit(f"candidate union drift: manifest={actual}, runner={expected}")
PY

date '+train_start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=$RUN_ID; physical_gpu=$GPU_ID; concurrent_gpu_experiments=1; train_union=$TRAIN_BLOCKS"
python -u "$PROJECT_ROOT/code/research_propagation/quantize_consumer_projected.py" \
  --model "$SOURCE" --output-dir "$RUN_DIR/candidate" --candidate-blocks "$TRAIN_BLOCKS" \
  --mode loq --dataset NeelNanda/pile-10k --bits 3 --group-size 128 --seqlen 2048 \
  --nsamples 32 --iters 50 --batch-size 4 --device-map 0 --seed 42 \
  --last-block model.layers.39 --middle-lr 0.02 --last-lr 0.01 --optimizer signsgd \
  --enable-alg-ext --huber-delta 1.0 --temperature 0.65 --lambda-fwd-kl 0.1 \
  --anchor-strength 0.05 --qdq-displacement-budget 0.1 --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 --qdq-metric weight --lr-scheduler cosine --eta-min-ratio 0.05 \
  --force-llm-mode --export-format auto_gptq --deterministic \
  --experiment-name "$RUN_ID" >"$RUN_DIR/candidate_train.log" 2>&1
python -u "$PROJECT_ROOT/code/research_propagation/evaluate_frozen_selection_replay.py" \
  --run-dir "$RUN_DIR" --output "$RUN_DIR/frozen_heldout_replay.json" \
  --expected-k 6 --model-depth 40 --confidence-delta 0.05 \
  >"$RUN_DIR/frozen_heldout_replay.log" 2>&1

python - "$RUN_DIR" "$REPORT" "$RUN_ID" "$PROBE_ELAPSED" <<'PY'
import json
import sys
from pathlib import Path

run_dir, report, run_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
probe_seconds = float(sys.argv[4])
replay = json.loads((run_dir / "frozen_heldout_replay.json").read_text())
manifest = json.loads((run_dir / "manifest.json").read_text())
exp = json.loads((run_dir / "candidate" / "exp_config.json").read_text())
candidate_seconds = float(exp["candidate_generation_cost"]["wall_seconds_including_load_cache_optimization_export"])
cost = {
    "bir_probe_elapsed_seconds": probe_seconds,
    "candidate_training_wall_seconds": candidate_seconds,
    "candidate_training_blocks": len(manifest["union_blocks"]),
    "candidate_training_steps": len(manifest["union_blocks"]) * 50,
    "preparation_cost_seconds": probe_seconds + candidate_seconds,
    "heldout_replay_seconds": float(replay.get("elapsed_seconds", 0.0)),
    "full_pool_wallclock_measured": False,
    "quality_evaluation_included": False,
}
(run_dir / "preparation_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
rows = []
for lane, item in replay["lanes"].items():
    d = item["risk_delta"]
    rows.append(f"| {lane} | `{item['frozen_blocks']}` | {d['mean_nll']:+.8f} | {d['mean_margin_violation']:+.8f} | {d['confident_flip_rate']:+.8f} | {item['descriptive_resolution_gate']['accepted']} |")
hybrid = json.loads((run_dir / "dcep_bir_selector.json").read_text())
bir = json.loads((run_dir / "bir_probe.json").read_text())
report.write_text(f'''# DCEP-BIR Qwen3-14B matched-six-lane strict risk replay

- 实验编号：`{run_id}`；单卡 GPU `{manifest["physical_gpu"]}`。
- DCEP-BIR 选择：`{hybrid["selected_blocks"]}`；BIR-only：`{bir["selected_blocks"]}`；DCEP top-6：`{manifest["lanes"]["dcep_sketch"]}`。
- 选择发生在候选训练前；provenance 由冻结 manifest 严格校验。

## 方法与成本

DCEP-BIR 在 DCEP LCB top-12 内枚举 K=6，用 `J(S)=-sum(q)+0.25*b(S)`，并要求 `sum(q)` 不低于 DCEP top-6 的 0.15 归一化质量预算。BIR 的 source--anchor/Fisher 项仅作为候选前集合交互代理，不是部署损失上界。

- BIR probe：{probe_seconds:.4f}s；candidate：{candidate_seconds:.4f}s；准备成本：{cost["preparation_cost_seconds"]:.4f}s。
- candidate union：`{manifest["union_blocks"]}`，{len(manifest["union_blocks"])} blocks / {len(manifest["union_blocks"])*50} configured steps。
- replay：WikiText-2 validation 24×2048，confidence delta=0.05；未包含完整 PPL/C4/lm_eval。

## Held-out risk

Anchor mean NLL：`{replay["anchor_risk"]["mean_nll"]:.8f}`。

| lane | frozen blocks | Δ mean NLL | Δ margin violation | Δ confident flip | gate |
|---|---|---:|---:|---:|---|
{chr(10).join(rows)}

冻结 provenance：`{replay["provenance"]["provenance_verified"]}`。

## 边界

本实验只验证 candidate-free selector 的集合风险与准备成本。DCEP-BIR 若不能不劣于 DCEP，不进入完整质量评测；不把 BIR 的连续 source 位移代理写成 packed-code 严格理论。
''', encoding="utf-8")
print(json.dumps({lane: item["risk_delta"] for lane, item in replay["lanes"].items()}, indent=2))
PY
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
