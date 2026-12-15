#!/usr/bin/env bash
set -euo pipefail

# Train-only, full-depth Qwen3-32B candidate selector preparation.
# Args: physical GPU IDs (source shards first, anchor shards last), timestamp,
# anchor stamp, source shard count, source memory cap, and anchor shard count.
GPU_LIST=${1:?physical GPU IDs required}
STAMP=${2:?timestamp YYYYMMDD-HHMMSS required}
ANCHOR_STAMP=${3:-20261023-053037}
SOURCE_SHARD_GPUS=${4:-2}
SOURCE_SHARD_MEMORY_GIB=${5:-36}
ANCHOR_SHARD_GPUS=${6:-1}
PROBE_SEQLEN=${QWEN3_32B_PROBE_SEQLEN:-512}
if [[ ! "$STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]]; then
  echo "timestamp must be YYYYMMDD-HHMMSS" >&2
  exit 2
fi
IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
if [[ ${#GPU_IDS[@]} -ne $((SOURCE_SHARD_GPUS + ANCHOR_SHARD_GPUS)) ]] || [[ "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
  echo "provide SOURCE_SHARD_GPUS source IDs followed by ANCHOR_SHARD_GPUS anchor IDs" >&2
  exit 2
fi

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESEARCH_ROOT="$CODE_ROOT/research_propagation"
RESULT_ROOT="$RESEARCH_ROOT/results/qwen3_32b_spcr_selector_${STAMP}"
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3-32B
ANCHOR_ROOT="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_${ANCHOR_STAMP}"
ANCHOR="$ANCHOR_ROOT/model"
PROBE_DIR="$RESULT_ROOT/train_probe"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_rc2a_ace_selector_${STAMP}.json"
ROLE_MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/qwen3_32b_spcr_roles_split42_seed42_source4x2048_${STAMP}.json"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
REPORT="$PROJECT_ROOT/report/qwen3_32b_spcr_selector_${STAMP}_实验报告.md"

[[ ! -e "$RESULT_ROOT" && ! -e "$SELECTOR" && ! -e "$ROLE_MANIFEST" ]] || {
  echo "refusing to reuse selector preparation output" >&2
  exit 2
}
[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$ANCHOR/model.safetensors.index.json" ]] || {
  echo "missing Qwen3-32B source or AutoRound anchor" >&2
  exit 2
}

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$CODE_ROOT:$RUNTIME_ROOT/runtime_site:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"
mkdir -p "$RESULT_ROOT" "$(dirname "$SELECTOR")" "$(dirname "$ROLE_MANIFEST")"

"$PYTHON" -u "$RESEARCH_ROOT/data_role_manifest.py" \
  --tokenizer "$SOURCE" \
  --output "$ROLE_MANIFEST" \
  --source-segments 4 \
  --source-pool-segments 16 \
  --seed 42 \
  --split-seed 42

"$PYTHON" -u -m research_propagation.probe_lcg_reachable_descent_cone \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$PROBE_DIR" \
  --segments 4 \
  --seqlen "$PROBE_SEQLEN" \
  --selected-count 64 \
  --selection-method lcg \
  --bits 3 \
  --group-size 128 \
  --source-shard-gpus "$SOURCE_SHARD_GPUS" \
  --source-shard-memory-gib "$SOURCE_SHARD_MEMORY_GIB" \
  --anchor-shard-gpus "$ANCHOR_SHARD_GPUS" \
  --trust-remote-code \
  > "$RESULT_ROOT/train_probe.log" 2>&1

"$PYTHON" -u "$RESEARCH_ROOT/select_rc2a_anytime_policy.py" \
  --probe "$PROBE_DIR/probe.json" \
  --output "$SELECTOR" \
  --soft-budget 3 \
  --hard-budget 4 \
  --confidence-z 1.0 \
  --residual-weight 1.0 \
  --curvature-weight 2.0 \
  > "$RESULT_ROOT/selector.log" 2>&1

"$PYTHON" - "$PROBE_DIR/probe.json" "$SELECTOR" "$ROLE_MANIFEST" "$RESULT_ROOT/freeze_manifest.json" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path
probe_path, selector_path, roles_path, output = map(Path, sys.argv[1:])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
queue = selector.get("ordered_acquisition_queue")
assert selector.get("depth") == 64 and selector.get("fold_count") == 4
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert roles.get("seed") == roles.get("split_seed") == 42
payload = {
    "method": "Qwen3-32B-RC2A-ACE-fused-SPCR-train-selector-v1",
    "model": "Qwen3-32B",
    "source": probe["source"],
    "anchor": probe["anchor"],
    "depth": selector["depth"],
    "fold_count": selector["fold_count"],
    "probe": str(probe_path.resolve()),
    "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "data_role_manifest": str(roles_path.resolve()),
    "data_role_manifest_sha256": hashlib.sha256(roles_path.read_bytes()).hexdigest(),
    "ordered_acquisition_queue": queue,
    "initial_exploitation_blocks": selector["initial_exploitation_blocks"],
    "reserved_exploration_blocks": selector["reserved_exploration_blocks"],
    "candidate_budget": 4,
    "probe_configuration": probe["configuration"],
    "quality_metrics_read": False,
    "heldout_or_test_read": False,
    "seed": roles["seed"],
    "split_seed": roles["split_seed"],
    "frozen_at_unix": time.time(),
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"queue": queue, "exploitation": payload["initial_exploitation_blocks"],
                  "reserve": payload["reserved_exploration_blocks"]}, ensure_ascii=False))
PY

"$PYTHON" - "$PROBE_DIR/probe.json" "$SELECTOR" "$RESULT_ROOT/freeze_manifest.json" "$REPORT" "$SOURCE_SHARD_GPUS" "$SOURCE_SHARD_MEMORY_GIB" <<'PY'
import json
import sys
from pathlib import Path
probe_path, selector_path, freeze_path, report_path = map(Path, sys.argv[1:5])
source_shard_gpus, source_shard_memory_gib = map(int, sys.argv[5:7])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
freeze = json.loads(freeze_path.read_text())
summary = probe["summary"]
probe_seqlen = int(probe["configuration"]["seqlen"])
anchor_shard_gpus = int(probe["configuration"]["anchor_shard_gpus"])
ranked = sorted(summary, key=lambda row: (-float(row["lcg_acquisition_score"]), int(row["block"])))
lines = [
    "# Qwen3-32B RC2A-ACE 全层候选预筛实验报告", "",
    "## 实验目的", "", "在 64 个 decoder block 的完整候选池上执行训练折预筛，为 Qwen3-32B SPCR 配对实验冻结模型专属队列。", "",
    "## 实验原理", "", "先用四个训练片段计算每层量化变量上的源重建梯度与锚点后缀任务梯度，再以正值中位数归一化一阶收益、残差对齐与曲率代价；RC2A 按跨折均值减一倍标准误排序，RC2A-ACE 将软预算前三名作为 exploitation，并按残差对齐加不确定性分数补一名 reserve。该预筛不读取验证/测试质量指标、不生成候选检查点，最终接受仍由候选精确验证与 CIRS 决定。", "",
    "## 实验步骤", "", "1. 用 Qwen3-32B 全浮点源对全部 64 层逐层计算训练签名。", "2. 对四个 Pile-10k source-reconstruction train folds 和四个 WikiText-2 task train folds，执行 " + str(probe_seqlen) + "-token 前向/梯度探测。", "3. 以 RC2A-ACE 配置（软预算3、硬预算4、z=1、残差权重1、曲率权重2）生成并冻结队列。", "4. 保存探针、selector、角色清单及 SHA256 回执，供后续参数实验复用。", "",
    "## 实验配置", "", "| 项目 | 配置 |", "|---|---|", "| 模型 | Qwen3-32B，64 层 |", "| 锚点 | AutoRound symmetric W3A16/G128，seed42 |", "| 预筛 source 数据 | NeelNanda/Pile-10k train，4 folds，seqlen=" + str(probe_seqlen) + " |", "| 预筛 task 数据 | WikiText-2 train，4 folds，seqlen=" + str(probe_seqlen) + " |", "| 后续 SPCR 角色清单 | seed42，source/task train folds 各 4×2048 tokens |", "| 多卡布局 | CUDA_VISIBLE_DEVICES=" + probe["cost"]["physical_gpu"] + f"；浮点源分片到逻辑 GPU 0–{source_shard_gpus - 1}（单卡上限 {source_shard_memory_gib} GiB），量化锚点分片到逻辑 GPU {source_shard_gpus}–{source_shard_gpus + anchor_shard_gpus - 1} |", "| 选择器 | RC2A-ACE，软3/硬4，z=1，残差权重1，曲率权重2 |", "| held-out/test | 不读取 |", "", "## 结果", "", f"- 全深度探测：{len(summary)} / 64 blocks。", f"- exploitation：{freeze['initial_exploitation_blocks']}。", f"- reserve：{freeze['reserved_exploration_blocks']}。", f"- 固定队列：{freeze['ordered_acquisition_queue']}。", "- 该队列是训练数据上的候选预算排序，不代表最终接受层或模型精度提升。", "", "## 证据文件", "", f"- Probe：`{probe_path}`", f"- Selector：`{selector_path}`", f"- Freeze manifest：`{freeze_path}`", "- Probe summary top scores：" + ", ".join(f"{row['block']} ({float(row['lcg_acquisition_score']):.6g})" for row in ranked[:8]), ""
]
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text("\n".join(lines), encoding="utf-8")
PY

printf 'status=completed\ncompleted_at=%s\nselector=%s\nprobe=%s\nfreeze_manifest=%s\nreport=%s\n' \
  "$(date --iso-8601=seconds)" "$SELECTOR" "$PROBE_DIR/probe.json" \
  "$RESULT_ROOT/freeze_manifest.json" "$REPORT" > "$RESULT_ROOT/COMPLETED.txt"
