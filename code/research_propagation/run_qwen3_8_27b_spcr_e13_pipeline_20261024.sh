#!/usr/bin/env bash
set -Eeuo pipefail

# Run a model-specific train-only selector, one frozen SPCR-E13 candidate
# budget, CIRS, and final quality evaluation for Qwen3.8-27B.
# Args: two, three, or four physical GPU IDs, timestamp, clean AutoRound text anchor.
GPU_LIST=${1:?two, three, or four comma-separated physical GPU IDs required}
STAMP=${2:?timestamp YYYYMMDD-HHMMSS required}
ANCHOR=${3:?clean AutoRound Qwen3.8-27B text checkpoint required}
IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
GPU_COUNT=${#GPU_IDS[@]}
if [[ ( $GPU_COUNT -ne 2 && $GPU_COUNT -ne 3 && $GPU_COUNT -ne 4 ) || "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
  echo "provide exactly two, three, or four unique physical GPU IDs" >&2
  exit 2
fi
[[ "$STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]] || { echo "invalid timestamp" >&2; exit 2; }
for id in "${GPU_IDS[@]}"; do [[ "$id" =~ ^[0-7]$ ]] || { echo "invalid GPU ID: $id" >&2; exit 2; }; done
[[ "$(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l)" -eq "$GPU_COUNT" ]] || { echo "GPU IDs must be unique" >&2; exit 2; }
case "$GPU_COUNT" in
  2) SOURCE_SHARD_GPUS=1; ANCHOR_SHARD_GPUS=1; SOURCE_SHARD_MEMORY_GIB=72; OFFLOAD_SOURCE_BEFORE_ANCHOR=0 ;;
  3) SOURCE_SHARD_GPUS=1; ANCHOR_SHARD_GPUS=2; SOURCE_SHARD_MEMORY_GIB=72; OFFLOAD_SOURCE_BEFORE_ANCHOR=1 ;;
  4) SOURCE_SHARD_GPUS=2; ANCHOR_SHARD_GPUS=2; SOURCE_SHARD_MEMORY_GIB=36; OFFLOAD_SOURCE_BEFORE_ANCHOR=0 ;;
esac

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
CODE_ROOT="$PROJECT_ROOT/code"
RESEARCH_ROOT="$CODE_ROOT/research_propagation"
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
RUNTIME_CODE_ROOT="$RUNTIME_ROOT/code"
RUNTIME_RESEARCH_ROOT="$RUNTIME_CODE_ROOT/research_propagation"
RESULT_ROOT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021"
TEXT_SOURCE="$PROJECT_ROOT/code/table_fill_runtime_20261021/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158"
REUSE_SELECTOR_STAMP=${PERBLOCK_REUSE_SELECTOR_STAMP:-}
ROLE_STAMP=${REUSE_SELECTOR_STAMP:-$STAMP}
ROLE_MANIFEST="$RESEARCH_ROOT/configs/data_roles/qwen3_8_27b_spcr_roles_split42_seed42_source4x2048_$ROLE_STAMP.json"
SELECTOR="$RESEARCH_ROOT/configs/feishu_gaps_20261022/qwen3_8_27b_spcr_rc2a_ace_selector_$STAMP.json"
PROBE_DIR="$RESULT_ROOT/qwen3_8_27b_spcr_selector_$STAMP/train_probe"
SELECTOR_ROOT="$RESULT_ROOT/qwen3_8_27b_spcr_selector_$STAMP"
LABEL="qwen3_8_27b_spcr_e13_beta0p35_gamma0p55_$STAMP"
OUT="$RESULT_ROOT/$LABEL"
REPORT="$PROJECT_ROOT/report/${LABEL}_实验报告.md"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

[[ -s "$TEXT_SOURCE/config.json" && -s "$TEXT_SOURCE/language_scope_manifest.json" ]] || {
  echo "missing exact Qwen3.8-27B text source" >&2
  exit 2
}
[[ -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]] || { echo "missing anchor or C4 input" >&2; exit 2; }
[[ ! -e "$OUT" && ! -e "$REPORT" && ! -e "$SELECTOR" && ! -e "$SELECTOR_ROOT" ]] || {
  echo "refusing to reuse an existing experiment artifact" >&2
  exit 2
}
if [[ -z "$REUSE_SELECTOR_STAMP" && -e "$ROLE_MANIFEST" ]]; then
  echo "refusing to reuse an existing data-role manifest" >&2
  exit 2
fi
if [[ -n "$REUSE_SELECTOR_STAMP" ]]; then
  [[ "$REUSE_SELECTOR_STAMP" =~ ^[0-9]{8}-[0-9]{6}$ ]] || {
    echo "invalid PERBLOCK_REUSE_SELECTOR_STAMP" >&2
    exit 2
  }
fi

mkdir -p "$OUT" "$SELECTOR_ROOT" "$PROBE_DIR" "$(dirname "$SELECTOR")" "$(dirname "$ROLE_MANIFEST")"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export PATH="/data01/home/zukang.xu/anaconda3/envs/xh2/bin:$PATH"
export PYTHONPATH="$RUNTIME_CODE_ROOT:$RUNTIME_ROOT/runtime_site:$CODE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$PROJECT_ROOT"

if [[ -z "$REUSE_SELECTOR_STAMP" ]]; then
  "$PYTHON" -u "$RUNTIME_RESEARCH_ROOT/data_role_manifest.py" \
    --tokenizer "$TEXT_SOURCE" --output "$ROLE_MANIFEST" \
    --source-segments 4 --source-pool-segments 16 --seed 42 --split-seed 42

  # Freeze a Qwen3.8-27B-specific queue from train-only source/task signatures;
  # the probe reads no CIRS or test metrics and never constructs a saved model.
  "$PYTHON" -u -m research_propagation.probe_lcg_reachable_descent_cone \
    --source "$TEXT_SOURCE" --anchor "$ANCHOR" --output "$PROBE_DIR" \
    --segments 4 --seqlen 512 --selected-count 64 --selection-method lcg \
    --bits 3 --group-size 128 --source-shard-gpus "$SOURCE_SHARD_GPUS" \
    --source-shard-memory-gib "$SOURCE_SHARD_MEMORY_GIB" --anchor-shard-gpus "$ANCHOR_SHARD_GPUS" --trust-remote-code \
    > "$SELECTOR_ROOT/train_probe.log" 2>&1

  "$PYTHON" -u -m research_propagation.select_rc2a_anytime_policy \
    --probe "$PROBE_DIR/probe.json" --output "$SELECTOR" \
    --soft-budget 3 --hard-budget 4 --confidence-z 1.0 \
    --residual-weight 1.0 --curvature-weight 2.0 \
    > "$SELECTOR_ROOT/selector.log" 2>&1
else
  REUSED_SELECTOR="$RESEARCH_ROOT/configs/feishu_gaps_20261022/qwen3_8_27b_spcr_rc2a_ace_selector_$REUSE_SELECTOR_STAMP.json"
  REUSED_PROBE="$RESULT_ROOT/qwen3_8_27b_spcr_selector_$REUSE_SELECTOR_STAMP/train_probe/probe.json"
  "$PYTHON" - "$TEXT_SOURCE" "$ANCHOR" "$REUSED_PROBE" "$REUSED_SELECTOR" "$ROLE_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

source, anchor, probe_path, selector_path, roles_path = map(Path, sys.argv[1:])
for path in (probe_path, selector_path, roles_path):
    if not path.is_file():
        raise SystemExit(f"missing selector reuse input: {path}")
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
queue = selector.get("ordered_acquisition_queue")
assert probe.get("source") == str(source) and probe.get("anchor") == str(anchor)
assert probe.get("configuration", {}).get("selected_count") == 64
assert selector.get("depth") == 64 and selector.get("fold_count") == 4
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert roles.get("seed") == roles.get("split_seed") == 42
PY
  cp -- "$REUSED_PROBE" "$PROBE_DIR/probe.json"
  cp -- "$REUSED_SELECTOR" "$SELECTOR"
  printf 'reused_selector_stamp=%s\nsource=%s\nanchor=%s\n' \
    "$REUSE_SELECTOR_STAMP" "$TEXT_SOURCE" "$ANCHOR" > "$SELECTOR_ROOT/selector_reuse.txt"
fi

"$PYTHON" - "$TEXT_SOURCE" "$ANCHOR" "$PROBE_DIR/probe.json" "$SELECTOR" "$ROLE_MANIFEST" "$SELECTOR_ROOT/freeze_manifest.json" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

source, anchor, probe_path, selector_path, roles_path, output = map(Path, sys.argv[1:])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
queue = selector.get("ordered_acquisition_queue")
assert probe.get("source") == str(source)
assert probe.get("anchor") == str(anchor)
assert probe.get("configuration", {}).get("selected_count") == 64
assert selector.get("depth") == 64 and selector.get("fold_count") == 4
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert all(isinstance(block, int) and 0 <= block < 64 for block in queue)
assert roles.get("seed") == roles.get("split_seed") == 42
payload = {
    "method": "Qwen3.8-27B-RC2A-ACE-fused-SPCR-train-selector-v1",
    "model": "Qwen3.8-27B-text-backbone",
    "source": str(source.resolve()), "anchor": str(anchor.resolve()),
    "depth": 64, "fold_count": 4,
    "probe": str(probe_path.resolve()),
    "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()),
    "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "data_role_manifest": str(roles_path.resolve()),
    "data_role_manifest_sha256": hashlib.sha256(roles_path.read_bytes()).hexdigest(),
    "ordered_acquisition_queue": queue,
    "initial_exploitation_blocks": selector["initial_exploitation_blocks"],
    "reserved_exploration_blocks": selector["reserved_exploration_blocks"],
    "candidate_budget": 4, "probe_configuration": probe["configuration"],
    "quality_metrics_read": False, "heldout_or_test_read": False,
    "reused_selector_stamp": __import__("os").environ.get("PERBLOCK_REUSE_SELECTOR_STAMP") or None,
    "seed": 42, "split_seed": 42, "frozen_at_unix": time.time(),
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
PY

START_EPOCH=$(date +%s)
export PERBLOCK_SOURCE_SHARD_MEMORY_GIB="$SOURCE_SHARD_MEMORY_GIB"
SPCR_LAYOUT_ARGS=()
if [[ "$OFFLOAD_SOURCE_BEFORE_ANCHOR" -eq 1 ]]; then
  SPCR_LAYOUT_ARGS+=(--offload-source-before-anchor)
fi
"$PYTHON" -u "$RESEARCH_ROOT/run_qwen35_spcr_fused_objective_20261024.py" \
  --source "$TEXT_SOURCE" --anchor "$ANCHOR" --train-selector "$SELECTOR" \
  --run-dir "$OUT/spcr" --lane "$LABEL" \
  --validation-folds 1,2,3,4 --min-folds 2 --candidate-limit 4 --fixed-budget \
  --bits 3 --group-size 128 --seqlen 2048 --source-fold-count 4 \
  --suffix-linear-weight 1 --anchor-proximal-weight 0 --trust-remote-code --execute \
  --data-role-manifest "$ROLE_MANIFEST" --candidate-objective joint \
  --suffix-objective fused_band --fused-nu 1 --fused-gamma 0.55 \
  --fused-beta 0.35 --fused-temperature 0.65 --fused-topk 64 \
  --fused-bucket-floor 1e-12 --qdq-displacement-ratio 0.10 \
  --source-shard-gpus "$SOURCE_SHARD_GPUS" --anchor-shard-gpus "$ANCHOR_SHARD_GPUS" \
  "${SPCR_LAYOUT_ARGS[@]}" \
  > "$OUT/spcr.log" 2>&1

"$PYTHON" -u "$RUNTIME_RESEARCH_ROOT/run_budget_control_quality.py" \
  --source "$TEXT_SOURCE" --anchor "$ANCHOR" --source-run-dir "$OUT/spcr" \
  --lane "$LABEL" --run-dir "$OUT/quality" --c4-arrow "$C4_ARROW" \
  --data-role-manifest "$ROLE_MANIFEST" --device-map auto \
  --max-memory-per-gpu 24GiB --batch-size 1 --model-key qwen3_8_27b_spcr_e13_b0p35_g0p55 \
  --bitwidth-method Qwen3.8-27B-SPCR-E13-beta0.35-gamma0.55-W3A16-G128 \
  --bits 3 --group-size 128 > "$OUT/quality.log" 2>&1

"$PYTHON" - "$OUT" "$REPORT" "$GPU_LIST" "$STAMP" "$TEXT_SOURCE" "$ANCHOR" "$SELECTOR" "$ROLE_MANIFEST" "$(( $(date +%s) - START_EPOCH ))" "$SOURCE_SHARD_GPUS" "$ANCHOR_SHARD_GPUS" "$SOURCE_SHARD_MEMORY_GIB" "$OFFLOAD_SOURCE_BEFORE_ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

root, report_path = map(Path, sys.argv[1:3])
gpu_list, stamp, source, anchor, selector_path, roles_path, elapsed, source_shard_gpus, anchor_shard_gpus, source_memory_gib, offload_source_before_anchor = sys.argv[3:]
quality = json.loads((root / "quality/result_summary.json").read_text())
screen = json.loads((root / "spcr/exact" / root.name / "result_summary.json").read_text())
freeze = json.loads((root / "spcr/frozen/freeze_manifest.json").read_text())
selector = json.loads(Path(selector_path).read_text())
status = quality.get("status")
if status not in {"complete", "stopped_after_cirs_rejection", "no_positive_candidate"}:
    raise SystemExit(f"unexpected quality status: {status}")
quality_rows = []
for title, key, suffix in (
    ("WikiText-2 test PPL↓", "wikitext2_ppl", ""),
    ("C4 validation PPL (128×2048)↓", "c4_ppl_128x2048", ""),
    ("六项准确率宏平均↑", "six_task_macro", "%"),
    ("实测平均位宽", "effective_average_bits", " bit"),
):
    value = quality.get(key)
    shown = "未运行（CIRS未接受）" if value is None else (
        f"{100*float(value):.4f}%" if key == "six_task_macro" else f"{float(value):.6f}{suffix}"
    )
    quality_rows.append(f"| {title} | {shown} |")
lines = [
    "# Qwen3.8-27B SPCR-E13 主表配对实验报告", "",
    "## 实验目的", "",
    "补齐飞书第5.2节 Qwen3.8-27B 的 SPCR 行，与同模型 AutoRound W3A16/G128 锚点按相同 PPL、六任务与实际位宽口径配对。", "",
    "## 实验原理", "",
    "在无损抽取的64层 Qwen3.5 语言 backbone 上先用训练折 RC2A-ACE 冻结四块候选队列，再对每个候选执行 fused-band SPCR 单步更新、独立候选验证和 CIRS。线性注意力与全注意力层的后缀验证均重放其各自捕获的层上下文。只有通过 CIRS 的组合才进入最终质量评估。", "",
    "## 实验步骤", "",
    "1. 以 Qwen3.8-27B 的 source/task 训练角色清单生成四折、512-token 全层传播探针；不读取验证或测试质量。",
    "2. 用 RC2A-ACE 冻结64层中的四块候选队列，保存 probe、selector、角色清单及哈希回执。",
    "3. 在 W3A16/G128 AutoRound 锚点上用 fused-band 目标执行 E13，固定 β=0.35、γ=0.55、ν=1、T=0.65、top-k=64、QDQ位移比0.10。",
    "4. 用逐层上下文重放完成混合注意力层 CIRS，再评测 WikiText-2 test、C4 validation 128×2048、ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande及实际位宽。", "",
    "## 实验配置", "",
    "| 项目 | 配置 |", "|---|---|",
    f"| 模型 | Qwen3.8-27B；64层混合注意力语言 backbone |",
    f"| source | `{source}` |", f"| AutoRound锚点 | `{anchor}` |",
    f"| 候选选择 | RC2A-ACE；训练折四层传播探针；队列 `{selector['ordered_acquisition_queue']}` |",
    f"| 主方法 | SPCR-E13；B=4；W3A16/G128；β=0.35；γ=0.55；ν=1 |",
    f"| 数据角色 | seed42；四个 source reconstruction 与四个 task-gradient 窗口；seqlen=2048；`{roles_path}` |",
    f"| 评测 | WikiText-2 test；C4 validation 128×2048；六项 lm-eval；CIRS；packed位宽审计 |",
    f"| GPU | 28号机物理 GPU {gpu_list}；source 初始分片 {source_shard_gpus} 张；anchor 请求分片 {anchor_shard_gpus} 张；source 显存上限 {source_memory_gib} GiB/卡；source先卸载至CPU再将anchor铺满可见GPU={offload_source_before_anchor} |", f"| 运行时间 | {elapsed} 秒；时间戳 {stamp} |", f"| 质量状态 | {status} |", "",
    "## 实验结果", "", "| 指标 | 结果 |", "|---|---:|",
    *quality_rows,
    f"| CIRS接受块 | {quality.get('accepted_blocks', [])} |",
    f"| 精确探针选中块 | {screen.get('exact_selected_blocks', [])} |",
    f"| 预冻结候选块 | {freeze.get('frozen_candidate_blocks', [])} |", "",
    "## 证据文件", "",
    f"- 完整结果目录：`{root}`", f"- 训练探针：`{root.parent / ('qwen3_8_27b_spcr_selector_' + stamp) / 'train_probe/probe.json'}`",
    f"- 选择器：`{selector_path}`", f"- 角色清单：`{roles_path}`",
    "- SPCR筛选和质量摘要：`spcr/exact/` 与 `quality/result_summary.json`", "",
]
report_path.write_text("\n".join(lines), encoding="utf-8")
print(f"report={report_path}")
PY

QUALITY_STATUS=$("$PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("status",""))' "$OUT/quality/result_summary.json")
printf 'status=completed\nquality_status=%s\ncompleted_at=%s\ntotal_wall_seconds=%s\nresult_root=%s\nreport=%s\nselector=%s\nrole_manifest=%s\n' \
  "$QUALITY_STATUS" "$(date --iso-8601=seconds)" "$(( $(date +%s) - START_EPOCH ))" "$OUT" "$REPORT" "$SELECTOR" "$ROLE_MANIFEST" \
  > "$OUT/COMPLETED.txt"
