#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi
GPU_ID="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="dcep_decision_guard_qwen3_14b_matched5_20260923-1750"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
SOURCE="/data01/datasets/Qwen3-14B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_14b_w3_autoround_full_128x2048_i200_20260825/model"
RAW_PROBE="$PROJECT_ROOT/code/research_propagation/results/dcep_sketch_qwen3_14b_gate0_20260923-0830/probe.json"
REPORT="$PROJECT_ROOT/report/dcep_decision_guard_qwen3_14b_matched5_result_20260923-1750.md"
[[ ! -e "$RUN_DIR" ]] || { echo "refusing to reuse $RUN_DIR" >&2; exit 73; }
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/quantization_config.json" && -s "$RAW_PROBE" ]]
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python - "$RAW_PROBE" "$RUN_DIR/clean_probe.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
source, output = map(Path, sys.argv[1:])
payload = json.loads(source.read_text(encoding="utf-8"))
posthoc = payload.pop("historical_positive_recall_posthoc", None)
if posthoc is not None and posthoc.get("historical_positive_blocks") not in ([], None):
    raise SystemExit("refusing to clean a probe containing non-empty historical positives")
payload["cleaning_note"] = "Removed empty posthoc historical audit field; selection remains train-only."
payload["clean_source_probe"] = str(source.resolve())
payload["clean_source_probe_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY

GUARD_START="$(date +%s.%N)"
python -u "$PROJECT_ROOT/code/research_propagation/select_dcep_decision_guard.py" \
  --probe "$RUN_DIR/clean_probe.json" \
  --output "$RUN_DIR/dcep_guard_selection.json" \
  --k 6
GUARD_END="$(date +%s.%N)"
python - "$GUARD_START" "$GUARD_END" "$RUN_DIR/guard_selector_cost.json" <<'PY'
import json, sys
start, end, output = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
json.dump({"selector_wall_seconds": end - start, "probe_reused": True}, open(output, "w"), indent=2)
PY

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

python - "$RUN_DIR/clean_probe.json" "$RUN_DIR/dcep_guard_selection.json" "$RUN_DIR/lanes.json" <<'PY'
import json, sys
probe = json.load(open(sys.argv[1]))
guard = json.load(open(sys.argv[2]))
lanes = {
    "dcep_sketch": [int(x) for x in probe["selected_blocks"]],
    "dcep_guard": [int(x) for x in guard["selected_blocks"]],
    "signed_linear": [int(x) for x in probe["controls"]["signed_linear"]],
    "local_error": [int(x) for x in probe["controls"]["local_error"]],
    "riub_proxy": [int(x) for x in probe["controls"]["riub_proxy"]],
}
json.dump(lanes, open(sys.argv[3], "w"), indent=2)
print(json.dumps(lanes, ensure_ascii=False))
PY
LANES_JSON="$(tr -d '\n' < "$RUN_DIR/lanes.json")"

python "$PROJECT_ROOT/code/research_propagation/freeze_multi_selection_manifest.py" \
  --run-dir "$RUN_DIR" --source "$SOURCE" --anchor "$ANCHOR" --probe "$RUN_DIR/clean_probe.json" \
  --dcep-guard-selector "$RUN_DIR/dcep_guard_selection.json" \
  --lanes "$LANES_JSON" --gpu "$GPU_ID" --gpu-bus "$GPU_BUS_ID" \
  --gpu-memory-mib "$GPU_USED_MIB" --gpu-utilization-pct "$GPU_UTIL_PCT"
TRAIN_BLOCKS="$(python - "$RUN_DIR/manifest.json" <<'PY'
import json, sys
print(",".join(str(x) for x in json.load(open(sys.argv[1]))["union_blocks"]))
PY
)"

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

python - "$RUN_DIR" "$REPORT" "$RAW_PROBE" "$RUN_ID" <<'PY'
import json, sys
from pathlib import Path
run_dir, report, raw_probe, run_id = map(Path, sys.argv[1:])
replay = json.loads((run_dir / "frozen_heldout_replay.json").read_text())
manifest = json.loads((run_dir / "manifest.json").read_text())
guard = json.loads((run_dir / "dcep_guard_selection.json").read_text())
probe = json.loads((run_dir / "clean_probe.json").read_text())
exp = json.loads((run_dir / "candidate" / "exp_config.json").read_text())
guard_cost = json.loads((run_dir / "guard_selector_cost.json").read_text())
candidate_wall = float(exp["candidate_generation_cost"]["wall_seconds_including_load_cache_optimization_export"])
probe_elapsed = float(probe.get("timing", {}).get("elapsed_seconds", 0.0))
cost = {
    "reused_dcep_probe_seconds": probe_elapsed,
    "incremental_guard_selector_seconds": float(guard_cost["selector_wall_seconds"]),
    "candidate_training_wall_seconds": candidate_wall,
    "candidate_training_blocks": len(manifest["union_blocks"]),
    "preparation_cost_seconds_if_probe_reused": float(guard_cost["selector_wall_seconds"]) + candidate_wall,
    "preparation_cost_seconds_including_reused_probe": probe_elapsed + float(guard_cost["selector_wall_seconds"]) + candidate_wall,
    "quality_evaluation_included": False,
}
(run_dir / "preparation_cost.json").write_text(json.dumps(cost, indent=2) + "\n")
rows = []
for lane, item in replay["lanes"].items():
    d = item["risk_delta"]
    rows.append(f"| {lane} | `{item['frozen_blocks']}` | {d['mean_nll']:+.8f} | {d['mean_margin_violation']:+.8f} | {d['confident_flip_rate']:+.8f} | {item['descriptive_resolution_gate']['accepted']} |")
report.write_text(f'''# DCEP Decision-Guard Qwen3-14B matched five-lane held-out replay

- 实验编号：`{run_id}`
- 目的：比较原始 DCEP、decision-guard 与三个预算匹配控制器。
- 设备：单卡 GPU `{manifest["physical_gpu"]}`；选择在候选训练前冻结。

## 实验原理

Decision-guard 只读取 clean train-only DCEP probe，在 LCB 上加入不确定性、W3 code 饱和、事件正负失衡和模块压力惩罚。原始 DCEP probe 被复用，故新增选择成本只包含 CPU guard selector；所有 lane 共享一次 candidate pool 训练。

## 实验配置

- 模型：Qwen3-14B；W3/G128；candidate union：`{manifest["union_blocks"]}`（{len(manifest["union_blocks"])} blocks）
- calibration：DCEP probe 使用 WikiText-2 train 4×2048；candidate 使用 Pile-10k 32×2048、每 block 50 steps、LOQ SignSGD
- replay：WikiText-2 validation 第 8--31 段，共 24×2048 tokens
- 原始 probe：`{raw_probe.resolve()}`；本轮没有读取其空 posthoc 历史审计字段

## 选择结果

- DCEP：`{manifest["lanes"]["dcep_sketch"]}`
- Decision-Guard：`{manifest["lanes"]["dcep_guard"]}`
- guard 是否返回 DCEP：`{guard["returned_dcep_topk"]}`
- guard 公式：`{guard["formula"]}`

## 成本

- 复用 DCEP probe：`{probe_elapsed:.4f}` s（共享 train-only probe）
- 新增 guard selector：`{guard_cost["selector_wall_seconds"]:.4f}` s
- 共享 candidate training：`{candidate_wall:.4f}` s
- 若 probe 已存在的增量成本：`{cost["preparation_cost_seconds_if_probe_reused"]:.4f}` s

## Held-out replay 结果

Anchor mean NLL 为 `{replay["anchor_risk"]["mean_nll"]:.8f}`。delta 为 lane proposal 减 anchor，负值表示风险下降。

| lane | frozen blocks | Δ mean NLL | Δ margin violation | Δ confident flip | descriptive gate |
|---|---|---:|---:|---:|---|
{chr(10).join(rows)}

## 结论与限制

只有 decision-guard 在同一 candidate pool 和同一 held-out replay 上不劣于 DCEP，才能支持门控有效；若三项风险变差，则本实验是负结果。该 replay 不是完整 PPL、C4 或 lm_eval 评测，也不证明统计显著性、跨模型泛化或 ICLR/SOTA；不包含种子消融。
''', encoding="utf-8")
print(json.dumps({lane: item["risk_delta"] for lane, item in replay["lanes"].items()}, indent=2))
PY
date '+finish_local=%Y-%m-%dT%H:%M:%S%z'
