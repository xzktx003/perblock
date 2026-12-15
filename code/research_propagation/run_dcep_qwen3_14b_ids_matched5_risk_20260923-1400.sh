#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_qwen3_14b_ids_matched5_risk_20260923-1400"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
PROBE="$RUN_DIR/probe.json"
IDS_SELECTOR="$RUN_DIR/dcep_ids_selector.json"
REPORT="$PROJECT_ROOT/report/dcep_qwen3_14b_ids_matched5_risk_result_20260923-1400.md"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" ]]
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

date '+probe_start_local=%Y-%m-%dT%H:%M:%S%z'
python -u "$PROJECT_ROOT/code/research_propagation/probe_dcep_sketch_prior.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$PROBE" \
  --segments 4 --seqlen 2048 --selected-count 6 --bits 3 --group-size 128 \
  --sample-size 2048 --rank-by lower_confidence_bound --dtype bfloat16 \
  --seed 20260923 --report "$PROJECT_ROOT/report/dcep_qwen3_14b_ids_probe_20260923-1400.md"
date '+probe_finish_local=%Y-%m-%dT%H:%M:%S%z'

python -u "$PROJECT_ROOT/code/research_propagation/select_dcep_interaction_diverse.py" \
  --probe "$PROBE" --output "$IDS_SELECTOR" --k 6 --quality-multiplier 2 \
  --diversity-lambda 0.1 --diversity-beta 1.0

python - "$PROBE" "$IDS_SELECTOR" "$RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path
probe_path, selector_path, run_dir = map(Path, sys.argv[1:4])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
lanes = {
    "dcep_sketch": [int(x) for x in probe["selected_blocks"]],
    "dcep_ids": [int(x) for x in selector["selected_blocks"]],
    "signed_linear": [int(x) for x in probe["controls"]["signed_linear"]],
    "local_error": [int(x) for x in probe["controls"]["local_error"]],
    "riub_proxy": [int(x) for x in probe["controls"]["riub_proxy"]],
}
union = sorted({block for values in lanes.values() for block in values})
(run_dir / "lanes.json").write_text(json.dumps(lanes, indent=2) + "\n")
(run_dir / "train_blocks.txt").write_text(",".join(str(x) for x in union) + "\n")
print(json.dumps({"lanes": lanes, "union": union}, indent=2))
PY

LANES_JSON="$(cat "$RUN_DIR/lanes.json")"
TRAIN_BLOCKS="$(cat "$RUN_DIR/train_blocks.txt")"
python "$PROJECT_ROOT/code/research_propagation/freeze_multi_selection_manifest.py" \
  --run-dir "$RUN_DIR" --source "$SOURCE" --anchor "$ANCHOR" --probe "$PROBE" \
  --ids-selector "$IDS_SELECTOR" --lanes "$LANES_JSON" --gpu "$GPU_ID" \
  --gpu-bus "$GPU_BUS_ID" --gpu-memory-mib "$GPU_USED_MIB" \
  --gpu-utilization-pct "$GPU_UTIL_PCT"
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

python - "$RUN_DIR" "$REPORT" "$RUN_ID" <<'PY'
import json
import sys
from pathlib import Path
run_dir, report, run_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
replay = json.loads((run_dir / "frozen_heldout_replay.json").read_text())
manifest = json.loads((run_dir / "manifest.json").read_text())
probe = json.loads((run_dir / "probe.json").read_text())
exp = json.loads((run_dir / "candidate" / "exp_config.json").read_text())
probe_seconds = float(probe["timing"]["elapsed_seconds"])
candidate_seconds = float(exp["candidate_generation_cost"]["wall_seconds_including_load_cache_optimization_export"])
cost = {
    "probe_elapsed_seconds": probe_seconds,
    "candidate_training_wall_seconds": candidate_seconds,
    "candidate_training_blocks": len(manifest["union_blocks"]),
    "candidate_training_steps": len(manifest["union_blocks"]) * 50,
    "matched_lanes": len(manifest["lanes"]),
    "preparation_cost_seconds": probe_seconds + candidate_seconds,
    "heldout_replay_seconds": float(replay.get("elapsed_seconds", 0.0)),
    "configured_step_fraction_vs_40_block_2000_step_reference": (len(manifest["union_blocks"]) * 50) / (40 * 50),
    "full_pool_wallclock_measured": False,
    "quality_evaluation_included": False,
}
(run_dir / "preparation_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
rows = []
for lane, item in replay["lanes"].items():
    d = item["risk_delta"]
    rows.append(f"| {lane} | `{item['frozen_blocks']}` | {d['mean_nll']:+.8f} | {d['mean_margin_violation']:+.8f} | {d['confident_flip_rate']:+.8f} | {item['descriptive_resolution_gate']['accepted']} |")
probe_sel = probe["selected_blocks"]
selector = json.loads((run_dir / "dcep_ids_selector.json").read_text())
report.write_text(f'''# DCEP-IDS Qwen3-14B matched five-lane risk replay\n\n- 实验编号：`{run_id}`\n- 实验时间：2026-09-23\n- 目的：比较原始 DCEP、DCEP-IDS、signed-linear、local-error、RIUB。\n- 设备：单卡 GPU {manifest["physical_gpu"]}；选择在候选训练前冻结。\n\n## 实验原理\n\n原始 DCEP 的 selected blocks 为 `{probe_sel}`。DCEP-IDS 从 LCB top-12 train-only shortlist 中使用 16 维 packed-code event CountSketch，贪心最大化质量项与 log-det 多样性项，lambda=0.1、beta=1.0；不读取 held-out/test，不训练候选块。IDS 选择为 `{selector["selected_blocks"]}`。\n\n## 实验配置\n\n- 模型：Qwen3-14B；W3/G128；K=6；candidate union：`{manifest["union_blocks"]}`。\n- replay：WikiText-2 validation segments 8--31，24×2048 tokens；family confidence delta=0.05。\n- 候选准备成本：probe {probe_seconds:.4f}s + candidate wall {candidate_seconds:.4f}s = {cost["preparation_cost_seconds"]:.4f}s；配置 step 比例为 {cost["configured_step_fraction_vs_40_block_2000_step_reference"]:.2%}，不是实测 full-pool 加速。\n\n## 实验结果\n\nAnchor held-out mean NLL 为 `{replay["anchor_risk"]["mean_nll"]:.8f}`；表中 delta 为 proposal 减 anchor。\n\n| lane | frozen blocks | Δ mean NLL | Δ margin violation | Δ confident flip | descriptive gate |\n|---|---|---:|---:|---:|---|\n{chr(10).join(rows)}\n\n冻结 provenance：`{replay["provenance"]["provenance_verified"]}`；selection/test isolation 由 evaluator 校验。\n\n## 结论与限制\n\n本轮只验证集合级 selector 的 matched risk，不包含完整 PPL/C4/lm_eval。只有当 IDS 相对原始 DCEP 在风险与成本约束下不退化，才可进入完整质量评测；若退化则保留为负结果。event signature 是 CountSketch 近似，不是严格 Hessian 二阶证明；本实验不支持 SOTA 或 ICLR 主会结论。\n''', encoding="utf-8")
print(json.dumps({lane: item["risk_delta"] for lane, item in replay["lanes"].items()}, indent=2))
PY
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
