#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_qwen3_14b_matched5_transport_risk_20260923-1320"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_14b_gate0_20260923-0830/probe.json"
REPORT="$PROJECT_ROOT/report/dcep_qwen3_14b_matched5_transport_risk_result_20260923-1320.md"
LANES_JSON='{"dcep_sketch":[35,0,2,12,5,10],"dcep_transport":[0,2,5,10,12,24],"signed_linear":[39,36,27,37,32,35],"local_error":[39,38,37,36,35,19],"riub_proxy":[19,6,39,38,7,8]}'
TRAIN_BLOCKS="0,2,5,6,7,8,10,12,19,24,27,32,35,36,37,38,39"
PROBE_ELAPSED="104.88034665770829"

[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" && -s "$PROBE" ]]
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

python -u "$PROJECT_ROOT/code/research_propagation/select_dcep_transport_constrained.py" \
  --probe "$PROBE" --output "$RUN_DIR/dcep_transport_selector.json" --k 6 --z 1.96 --budget-factor 1.0
python "$PROJECT_ROOT/code/research_propagation/freeze_multi_selection_manifest.py" \
  --run-dir "$RUN_DIR" --source "$SOURCE" --anchor "$ANCHOR" --probe "$PROBE" \
  --transport-selector "$RUN_DIR/dcep_transport_selector.json" --lanes "$LANES_JSON" \
  --gpu "$GPU_ID" --gpu-bus "$GPU_BUS_ID" --gpu-memory-mib "$GPU_USED_MIB" \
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

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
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

python - "$RUN_DIR" "$REPORT" "$PROBE_ELAPSED" "$RUN_ID" <<'PY'
import json
import sys
from pathlib import Path
run_dir = Path(sys.argv[1])
report = Path(sys.argv[2])
probe_elapsed = float(sys.argv[3])
run_id = sys.argv[4]
replay = json.loads((run_dir / "frozen_heldout_replay.json").read_text())
manifest = json.loads((run_dir / "manifest.json").read_text())
exp = json.loads((run_dir / "candidate" / "exp_config.json").read_text())
candidate_wall = float(exp["candidate_generation_cost"]["wall_seconds_including_load_cache_optimization_export"])
replay_elapsed = float(replay.get("elapsed_seconds", 0.0))
cost = {
    "probe_elapsed_seconds": probe_elapsed,
    "candidate_training_wall_seconds": candidate_wall,
    "candidate_training_blocks": len(manifest["union_blocks"]),
    "candidate_training_steps": len(manifest["union_blocks"]) * 50,
    "matched_lanes": len(manifest["lanes"]),
    "preparation_cost_seconds": probe_elapsed + candidate_wall,
    "heldout_replay_seconds": replay_elapsed,
    "configured_step_fraction_vs_40_block_2000_step_reference": (len(manifest["union_blocks"]) * 50) / (40 * 50),
    "full_pool_wallclock_measured": False,
    "quality_evaluation_included": False,
}
(run_dir / "preparation_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
rows = []
for lane, item in replay["lanes"].items():
    d = item["risk_delta"]
    rows.append(f"| {lane} | `{item['frozen_blocks']}` | {d['mean_nll']:+.8f} | {d['mean_margin_violation']:+.8f} | {d['confident_flip_rate']:+.8f} | {item['descriptive_resolution_gate']['accepted']} |")
anchor = replay["anchor_risk"]
report.write_text(f'''# DCEP-TR Qwen3-14B matched five-lane transport-risk replay\n\n- 实验编号：`{run_id}`\n- 实验时间：2026-09-23\n- 目的：在同一 candidate pool、anchor 和 frozen replay 上比较 DCEP、DCEP-TR、signed-linear、local-error、RIUB。\n- 设备：单卡 GPU {manifest["physical_gpu"]}；选择在候选训练前冻结。\n\n## 实验原理\n\nDCEP-TR 对每个 block 使用事件收益 lower confidence bound `score - 1.96*SE`，并约束所选 block 的 train-only residual norm 总和不超过 `K*median(residual)`；在所有 K=6 组合中精确选择目标最大的组合。该风险预算不读取 held-out/test。\n\n## 实验步骤\n\n1. Gate-0 train-only probe 生成 DCEP 与控制集合，CPU 生成 DCEP-TR。\n2. 写入 parent manifest、五个 selection.json 和 frozen manifest。\n3. 训练共享 {len(manifest["union_blocks"])}-block candidate pool（W3/G128、Pile-10k、32×2048、每 block 50 steps、LOQ SignSGD、seed 42）。\n4. 在 WikiText-2 validation segments 8--31 上执行五路冻结 teacher-risk replay。\n\n## 实验配置\n\n- 模型：Qwen3-14B；K=6；replay 为 24×2048 tokens；family confidence delta=0.05。\n- candidate union：`{manifest["union_blocks"]}`。\n- 准备成本：probe {probe_elapsed:.4f}s + candidate wall {candidate_wall:.4f}s = {cost["preparation_cost_seconds"]:.4f}s；配置 step 比例为 {cost["configured_step_fraction_vs_40_block_2000_step_reference"]:.2%}，不是实测 full-pool 加速。\n\n## 实验结果\n\nAnchor held-out mean NLL 为 `{anchor["mean_nll"]:.8f}`；表中 delta 为 proposal 减 anchor。\n\n| lane | frozen blocks | Δ mean NLL | Δ margin violation | Δ confident flip | descriptive gate |\n|---|---|---:|---:|---:|---|\n{chr(10).join(rows)}\n\n冻结 provenance：`{replay["provenance"]["provenance_verified"]}`；selection/test isolation 由 evaluator 校验。\n\n## 结论与限制\n\n本实验用于检验“收益下界 + 传播风险预算”的方法组合是否比原始 DCEP 更接近稳定性与 NLL 的 Pareto 前沿。若 DCEP-TR 仅改善某一个指标，应按 trade-off 报告，不得写成全面优于控制。实验不包含完整 PPL/lm_eval、跨架构验证或统计显著性检验，因此不单独支持 SOTA 或 ICLR 主会结论；validation split 曾参与历史开发，只能称为冻结 replay。\n''', encoding="utf-8")
print(json.dumps({lane: value["risk_delta"] for lane, value in replay["lanes"].items()}, indent=2))
PY
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
