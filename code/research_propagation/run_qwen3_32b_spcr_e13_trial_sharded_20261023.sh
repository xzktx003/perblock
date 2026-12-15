#!/usr/bin/env bash
set -Eeuo pipefail

# Args: two anchor GPUs, two source-shard GPUs, beta, gamma, label,
# AutoRound stamp, selector stamp, stage-state file.
GPU_LIST=${1:?four physical GPU IDs required}
FUSED_BETA=${2:?fused beta required}
FUSED_GAMMA=${3:?fused gamma required}
LABEL=${4:?timestamped run label required}
ANCHOR_STAMP=${5:?AutoRound stamp required}
SELECTOR_STAMP=${6:?frozen selector stamp required}
STAGE_FILE=${7:?dispatcher stage-state path required}
ANCHOR_SHARD_GPUS=2
SOURCE_SHARD_GPUS=2
SOURCE_SHARD_MEMORY_GIB=36
QUALITY_MAX_MEMORY_PER_GPU=24GiB
RESUME_QUALITY=${QWEN3_32B_RESUME_QUALITY:-0}

IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
if [[ "$RESUME_QUALITY" == 1 ]]; then
  if [[ ${#GPU_IDS[@]} -ne 1 ]] || [[ "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
    echo "quality resume requires one physical GPU ID" >&2
    exit 2
  fi
else
  if [[ ${#GPU_IDS[@]} -ne 4 ]] || [[ "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
    echo "provide two anchor GPUs followed by two source-shard GPUs" >&2
    exit 2
  fi
fi
QUALITY_GPU=${GPU_IDS[0]}
if [[ ${#GPU_IDS[@]} -ge 2 ]]; then
  ANCHOR_GPU_LIST="${GPU_IDS[0]},${GPU_IDS[1]}"
else
  ANCHOR_GPU_LIST=$QUALITY_GPU
fi

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
OUT="$RESULT_ROOT/$LABEL"
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3-32B
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_32b_w3_autoround_full_128x2048_i200_${ANCHOR_STAMP}/model"
ROLE_MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/qwen3_32b_spcr_roles_split42_seed42_source4x2048_${SELECTOR_STAMP}.json"
SELECTOR="$CODE_ROOT/research_propagation/configs/feishu_gaps_20261022/qwen3_32b_spcr_rc2a_ace_selector_${SELECTOR_STAMP}.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python

for path in "$SOURCE/config.json" "$ANCHOR/config.json" "$ANCHOR/model.safetensors.index.json" "$SELECTOR" "$ROLE_MANIFEST" "$C4_ARROW"; do
  [[ -s "$path" ]] || { echo "missing Qwen3-32B SPCR input: $path" >&2; exit 2; }
done
if [[ "$RESUME_QUALITY" == 1 ]]; then
  [[ -s "$OUT/screen_result_summary.json" && -s "$OUT/run/exact/$LABEL/result_summary.json" ]] || {
    echo "quality resume requires a completed screen result in $OUT" >&2
    exit 2
  }
else
  [[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
fi
mkdir -p "$OUT" "$RESULT_ROOT/logs"
trap 'rc=$?; printf "status=failed\nexit_code=%s\nfailed_at=%s\n" "$rc" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"; exit "$rc"' ERR

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PERBLOCK_SOURCE_SHARD_MEMORY_GIB="$SOURCE_SHARD_MEMORY_GIB"
export PYTHONPATH="$CODE_ROOT/research_propagation/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

START_EPOCH=$(date +%s)
if [[ "$RESUME_QUALITY" == 1 ]]; then
  printf 'stage=quality_resume\nactive_gpu_list=%s\n' "$QUALITY_GPU" > "$STAGE_FILE"
  [[ ! -s "$OUT/config.txt" || -s "$OUT/config_before_quality_resume.txt" ]] || \
    cp "$OUT/config.txt" "$OUT/config_before_quality_resume.txt"
  printf 'resumed_at=%s\nquality_gpu=%s\nquality_visible_gpu_count=1\nsource_run=%s\n' \
    "$(date --iso-8601=seconds)" "$QUALITY_GPU" "$OUT/run" > "$OUT/quality_resume_config.txt"
else
  printf 'stage=construct\nactive_gpu_list=%s\n' "$GPU_LIST" > "$STAGE_FILE"
  printf 'gpu_list=%s\nanchor_gpu_list=%s\nfused_beta=%s\nfused_gamma=%s\nseed=42\ncandidate_budget=4\nanchor_shard_gpus=%s\nsource_shard_gpus=%s\nsource_shard_memory_gib=%s\nquality_max_memory_per_gpu=%s\nmethod=RAUBA-SPCR-fused-topk-band-v1\n' \
    "$GPU_LIST" "$ANCHOR_GPU_LIST" "$FUSED_BETA" "$FUSED_GAMMA" "$ANCHOR_SHARD_GPUS" "$SOURCE_SHARD_GPUS" "$SOURCE_SHARD_MEMORY_GIB" "$QUALITY_MAX_MEMORY_PER_GPU" > "$OUT/config.txt"
fi

if [[ "$RESUME_QUALITY" != 1 ]]; then
"$PYTHON" -u -m research_propagation.run_spcr_fused_objective_ablation_20261021 \
  --source "$SOURCE" --anchor "$ANCHOR" --train-selector "$SELECTOR" \
  --run-dir "$OUT/run" --lane "$LABEL" \
  --validation-folds 1,2,3,4 --min-folds 2 --candidate-limit 4 --fixed-budget \
  --bits 3 --group-size 128 --seqlen 2048 --source-fold-count 4 \
  --suffix-linear-weight 1 --anchor-proximal-weight 0 --trust-remote-code --execute \
  --data-role-manifest "$ROLE_MANIFEST" --candidate-objective joint \
  --suffix-objective fused_band --fused-nu 1 --fused-gamma "$FUSED_GAMMA" \
  --fused-beta "$FUSED_BETA" --fused-temperature 0.65 --fused-topk 64 \
  --fused-bucket-floor 1e-12 --qdq-displacement-ratio 0.10 \
  --source-shard-gpus "$SOURCE_SHARD_GPUS" --anchor-shard-gpus "$ANCHOR_SHARD_GPUS" \
  > "$OUT/screen.log" 2>&1
fi

SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "SPCR runner finished without result summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT/screen_result_summary.json"

printf 'stage=quality\nactive_gpu_list=%s\n' "$QUALITY_GPU" > "$STAGE_FILE"
# The CIRS Gate-0 probe requires exactly one visible physical GPU. The fused
# screen remains sharded across four GPUs; final quality runs on one A100-80GB.
export CUDA_VISIBLE_DEVICES="$QUALITY_GPU"
BETA_KEY=${FUSED_BETA//./p}
GAMMA_KEY=${FUSED_GAMMA//./p}
QUALITY_EXIT=0
if "$PYTHON" -u "$CODE_ROOT/research_propagation/run_budget_control_quality.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --source-run-dir "$OUT/run" \
  --lane "$LABEL" --run-dir "$OUT/quality" --c4-arrow "$C4_ARROW" \
  --model-key "qwen3_32b_spcr_e13_b${BETA_KEY}_g${GAMMA_KEY}" \
  --bitwidth-method "Qwen3-32B-SPCR-E13-beta${FUSED_BETA}-gamma${FUSED_GAMMA}-W3A16-G128" \
  --bits 3 --group-size 128 --data-role-manifest "$ROLE_MANIFEST" \
  --device-map auto --max-memory-per-gpu "$QUALITY_MAX_MEMORY_PER_GPU" --batch-size 1 \
  > "$OUT/quality.log" 2>&1; then
  QUALITY_EXIT=0
else
  QUALITY_EXIT=$?
fi

QUALITY_SUMMARY="$OUT/quality/result_summary.json"
[[ -s "$QUALITY_SUMMARY" ]] || { echo "quality runner returned $QUALITY_EXIT without summary" >&2; exit 1; }
QUALITY_STATUS=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$QUALITY_SUMMARY")
case "$QUALITY_STATUS" in
  complete|stopped_after_cirs_rejection|no_positive_candidate) ;;
  *) echo "unusable quality status: $QUALITY_STATUS (exit=$QUALITY_EXIT)" >&2; exit 1 ;;
esac

"$PYTHON" - "$OUT" "$LABEL" "$FUSED_BETA" "$FUSED_GAMMA" "$QUALITY_STATUS" "$QUALITY_GPU" <<'PY'
import json
import sys
from pathlib import Path

root, label, beta, gamma, status, quality_gpu = sys.argv[1:]
root = Path(root)
quality = json.loads((root / "quality/result_summary.json").read_text())
screen = json.loads((root / "screen_result_summary.json").read_text())
rows = [
    "# Qwen3-32B SPCR-E13 参数实验报告", "",
    "## 实验目的", "",
    "在 AutoRound W3A16/G128 锚点上执行单组冻结候选预算的 SPCR-E13 融合目标实验，补充同模型配对结果并搜索相对锚点的质量改善。", "",
    "## 实验原理", "",
    "先使用训练折冻结的 RC2A-ACE 候选队列，在四个源重建折与四个任务梯度折上优化融合目标，再执行独立候选验证和 CIRS 认证。质量阶段只评估认证后模型；不以测试指标选择候选。", "",
    "## 实验步骤", "",
    "1. 读取同一 Qwen3-32B、W3A16/G128 AutoRound 锚点及冻结的 4-block selector。", 
    "2. 以 β=" + beta + "、γ=" + gamma + " 运行固定预算 fused-band 目标，seqlen=2048、seed42。",
    "3. 在独立的质量流程中执行 CIRS、组合检查、WikiText-2 test PPL、C4 validation 128×2048 PPL、六项 lm-eval 和实际位宽审计。",
    "4. 保存屏幕结果、质量摘要、模型产物及完整日志。", "",
    "## 实验配置", "",
    "| 项目 | 配置 |", "|---|---|",
    "| 模型 | Qwen3-32B，64 层 |",
    "| 锚点 | AutoRound symmetric W3A16/G128 |",
    "| 候选 | frozen RC2A-ACE，预算4；锚点2卡分片，源模型2卡分片 |",
    "| 融合参数 | ν=1，β=" + beta + "，γ=" + gamma + "，T=0.65，top-k=64 |",
    "| 质量评测设备 | A100 GPU " + quality_gpu + "（单卡，满足 CIRS Gate-0） |",
    "| 量化 / 数据 | W3A16/G128；seed42；序列长度2048 |",
    "| 主评测 | WikiText-2 test、C4 validation 128×2048、ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande |",
    "| 工具 | fused SPCR runner；`run_budget_control_quality.py`；`evaluate_ppl.py` 与 `evaluate_six_tasks.py`（lm-eval） |",
    "| 状态 | " + status + " |", "",
    "## 实验结果", "",
    "| 指标 | 结果 |", "|---|---:|",
    "| WikiText-2 PPL↓ | " + (f"{float(quality['wikitext2_ppl']):.6f}" if status == "complete" else "待实验") + " |",
    "| C4 PPL (128×2048)↓ | " + (f"{float(quality['c4_ppl_128x2048']):.6f}" if status == "complete" else "待实验") + " |",
    "| 六任务宏平均↑ | " + (f"{100*float(quality['six_task_macro']):.4f}%" if status == "complete" else "待实验") + " |",
    "| CIRS 接受块 | " + str(quality.get("accepted_blocks", [])) + " |",
    "| 有效平均位宽 | " + (str(quality.get("effective_average_bits", "待实验")) if status == "complete" else "待实验") + " |",
    "| 屏幕候选块 | " + str(screen.get("exact_selected_blocks", [])) + " |", "",
    "## 结果文件", "",
    "- 完整运行目录：`" + str(root.resolve()) + "`",
    "- 筛选摘要：`screen_result_summary.json`",
    "- 质量摘要：`quality/result_summary.json`",
    "- 量化后模型：`quality/quality/final/model`（仅 CIRS 通过时存在）", "",
]
path = Path("/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock/report") / f"{label}_实验报告.md"
path.write_text("\n".join(rows), encoding="utf-8")
print(f"report={path}")
PY

END_EPOCH=$(date +%s)
printf 'status=completed\nquality_status=%s\ncompleted_at=%s\ntotal_wall_seconds=%s\nscreen_summary=%s\nquality_summary=%s\nreport=%s\n' \
  "$QUALITY_STATUS" "$(date --iso-8601=seconds)" "$((END_EPOCH - START_EPOCH))" "$SUMMARY" "$QUALITY_SUMMARY" \
  "$PROJECT_ROOT/report/${LABEL}_实验报告.md" > "$OUT/COMPLETED.txt"
printf 'stage=done\nactive_gpu_list=\n' > "$STAGE_FILE"
