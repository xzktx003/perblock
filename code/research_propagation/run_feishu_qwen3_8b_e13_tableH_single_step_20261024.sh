#!/usr/bin/env bash
set -euo pipefail

# Matched one-step Table H arm: full SPCR (lambda=1) or source-only (lambda=0).
# The 100-second cap covers candidate construction and validation, not quality.
# Args: physical-gpu condition run-label
GPU=${1:?physical GPU index required}
CONDITION=${2:?condition required}
LABEL=${3:?timestamped run label required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be 0..7" >&2; exit 2; }
case "$CONDITION" in
  full_spcr) LINEAR_WEIGHT=1; BITWIDTH_METHOD=Qwen3-8B-E13-TableH-full-SPCR-W3A16-G128 ;;
  lambda0_single_step) LINEAR_WEIGHT=0; BITWIDTH_METHOD=Qwen3-8B-E13-TableH-lambda0-one-step-W3A16-G128 ;;
  *) echo "unsupported Table H condition: $CONDITION" >&2; exit 2 ;;
esac

CAP=100
PARALLEL_LOADING=${TABLEH_HF_PARALLEL_LOADING:-false}
PARALLEL_LOADING_WORKERS=${TABLEH_HF_PARALLEL_LOADING_WORKERS:-1}
[[ "$PARALLEL_LOADING" == true || "$PARALLEL_LOADING" == false ]] || { echo "TABLEH_HF_PARALLEL_LOADING must be true or false" >&2; exit 2; }
[[ "$PARALLEL_LOADING_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "TABLEH_HF_PARALLEL_LOADING_WORKERS must be a positive integer" >&2; exit 2; }
PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESULT_ROOT="$CODE_ROOT/research_propagation/results/feishu_gaps_20261021"
OUT="$RESULT_ROOT/$LABEL"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
SOURCE=/data01/home/zukang.xu/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
SELECTOR="$PROJECT_ROOT/code/research_propagation/results/rauba_rc2a_ace_tcapsynth_qwen3_8b_soft3_hard4_20260928-1500/frozen/selector.json"
MANIFEST="$CODE_ROOT/research_propagation/configs/data_roles/qwen3_8b_spcr_roles_split42_seed42_source4x2048.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
for path in "$SOURCE/config.json" "$ANCHOR/config.json" "$SELECTOR" "$MANIFEST" "$C4_ARROW"; do
  [[ -s "$path" ]] || { echo "missing Table H input: $path" >&2; exit 2; }
done
[[ ! -e "$OUT" ]] || { echo "refusing to reuse $OUT" >&2; exit 2; }
mkdir -p "$OUT" "$RESULT_ROOT/logs"

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING="$PARALLEL_LOADING" HF_PARALLEL_LOADING_WORKERS="$PARALLEL_LOADING_WORKERS"
export TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

STARTED_AT=$(date --iso-8601=seconds)
printf 'gpu=%s\ncondition=%s\nsuffix_linear_weight=%s\noptimizer=SignSGD\noptimizer_steps_per_candidate=1\nseed=42\ncandidate_budget=4\nqdq_displacement_ratio=0.10\nhf_parallel_loading=%s\nhf_parallel_loading_workers=%s\ncommon_time_cap_seconds=%s\ntime_cap_scope=candidate-construction-and-validation-runner-excluding-final-quality\n' \
  "$GPU" "$CONDITION" "$LINEAR_WEIGHT" "$PARALLEL_LOADING" "$PARALLEL_LOADING_WORKERS" "$CAP" > "$OUT.config.txt"
RUNNER_START_EPOCH=$(date +%s)
"$PYTHON" -u -m research_propagation.run_spcr_fused_objective_ablation_20261021 \
  --source "$SOURCE" --anchor "$ANCHOR" --train-selector "$SELECTOR" \
  --run-dir "$OUT/run" --lane "$LABEL" --validation-folds 1,2,3,4 \
  --min-folds 2 --candidate-limit 4 --fixed-budget --bits 3 --group-size 128 \
  --seqlen 2048 --source-fold-count 4 --suffix-linear-weight "$LINEAR_WEIGHT" \
  --suffix-norm-matching --anchor-proximal-weight 0 --trust-remote-code --execute \
  --data-role-manifest "$MANIFEST" --candidate-objective joint \
  --suffix-objective fused_band --fused-nu 1 --fused-gamma 1 --fused-beta 0.1 \
  --fused-temperature 0.65 --fused-topk 64 --fused-bucket-floor 1e-12 \
  --qdq-displacement-ratio 0.10 --terminal-feedback exact \
  > "$OUT.screen.log" 2>&1
ELAPSED=$(( $(date +%s) - RUNNER_START_EPOCH ))
printf '%s\n' "$ELAPSED" > "$OUT/runner_wall_seconds.txt"
SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SUMMARY" ]] || { echo "missing candidate summary: $SUMMARY" >&2; exit 1; }
cp "$SUMMARY" "$OUT/screen_result_summary.json"

QUALITY_STATUS=not_run_over_budget
if (( ELAPSED <= CAP )); then
  QUALITY_EXIT=0
  if "$PYTHON" -u "$CODE_ROOT/research_propagation/run_budget_control_quality.py" \
    --source "$SOURCE" --anchor "$ANCHOR" --source-run-dir "$OUT/run" \
    --lane "$LABEL" --run-dir "$OUT/quality" --c4-arrow "$C4_ARROW" \
    --model-key "qwen3_8b_e13_tableH_${CONDITION}" --bitwidth-method "$BITWIDTH_METHOD" \
    --bits 3 --group-size 128 --data-role-manifest "$MANIFEST" \
    > "$RESULT_ROOT/logs/${LABEL}.quality.log" 2>&1; then QUALITY_EXIT=0; else QUALITY_EXIT=$?; fi
  QUALITY_SUMMARY="$OUT/quality/result_summary.json"
  [[ -s "$QUALITY_SUMMARY" ]] || { echo "quality runner returned $QUALITY_EXIT without summary" >&2; exit 1; }
  QUALITY_STATUS=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status", ""))' "$QUALITY_SUMMARY")
  case "$QUALITY_STATUS" in complete|stopped_after_cirs_rejection|no_positive_candidate) ;; *) echo "unusable quality status: $QUALITY_STATUS" >&2; exit 1 ;; esac
else
  QUALITY_STATUS=over_budget
  printf 'status=over_budget\ntime_cap_seconds=%s\nrunner_wall_seconds=%s\nquality_metrics_run=false\n' "$CAP" "$ELAPSED" > "$OUT/time_cap_result.json"
fi

printf 'status=%s\nstarted_at=%s\ncompleted_at=%s\ncondition=%s\nrunner_wall_seconds=%s\ntime_cap_seconds=%s\nquality_summary=%s\n' \
  "$QUALITY_STATUS" "$STARTED_AT" "$(date --iso-8601=seconds)" "$CONDITION" "$ELAPSED" "$CAP" \
  "$OUT/quality/result_summary.json" > "$OUT/COMPLETED.txt"

REPORT="$PROJECT_ROOT/report/${LABEL}_实验报告.md"
mkdir -p "$PROJECT_ROOT/report"
"$PYTHON" - "$REPORT" "$OUT" "$CONDITION" "$LINEAR_WEIGHT" "$CAP" "$ELAPSED" "$QUALITY_STATUS" "$PARALLEL_LOADING" "$PARALLEL_LOADING_WORKERS" <<'PY'
import json
import sys
from pathlib import Path

report, out, condition, linear_weight, cap, elapsed, status, parallel_loading, parallel_workers = sys.argv[1:]
out = Path(out)
screen_path = out / "screen_result_summary.json"
screen = json.loads(screen_path.read_text())
quality_path = out / "quality" / "result_summary.json"
quality = json.loads(quality_path.read_text()) if quality_path.is_file() else {}
cost = screen.get("cost", {})
peak = cost.get("peak_cuda_allocated_bytes")
peak_gib = f"{peak / (1024**3):.3f} GiB" if isinstance(peak, (int, float)) else "未记录"
accepted = quality.get("accepted_blocks", screen.get("accepted_blocks", screen.get("selected_blocks", [])))
title = "完整 SPCR" if condition == "full_spcr" else "源重建（λ=0，单步）"
if quality.get("status") == "complete":
    result_lines = [
        f"- WikiText-2 test PPL：{quality.get('wikitext2_ppl')}",
        f"- C4 validation PPL（128×2048）：{quality.get('c4_ppl_128x2048')}",
        f"- 六任务宏平均准确率：{quality.get('six_task_macro')}",
        f"- 实测有效位宽：{quality.get('effective_average_bits')} bit/parameter",
    ]
else:
    result_lines = ["- 最终质量指标：未生成；按终态规则保留空值。"]
text = f"""# Qwen3-8B Table H：{title} 实验报告

## 实验目的

在与 Table H 多步源重建相同的 100 秒候选构造与验证时限内，测量该单步配置的接受状态、修复成本和最终质量。

## 实验原理

固定 Qwen3-8B AutoRound W3A16/G128 锚点、E13 冻结候选队列、seed42、四折验证、一次 SignSGD 更新、QDQ 位移比例 0.10 和 CIRS 验收。本次输出监督线性权重为 λ={linear_weight}。质量评测不计入 100 秒时限，也不参与候选选择；超时运行不作为等预算有效质量点。

## 实验步骤

1. 从固定源模型、AutoRound 锚点和冻结选择器载入候选队列 `[35,33,34,10]`。
2. 按四折、至少两折证据规则构造候选，并执行 QDQ、CIRS 与位宽审计。
3. 记录候选构造与验证时间；在 100 秒内完成时，运行 WikiText-2、C4 和六项 lm-eval 质量评测。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 / 锚点 | Qwen3-8B / AutoRound W3A16/G128 |
| 候选预算 / 队列 | B=4 / `[35,33,34,10]` |
| 目标 / 优化器 | λ={linear_weight} / SignSGD，每候选一步 |
| seed / 验证 | 42 / folds 1–4，最少 2 折 |
| QDQ / 时限 | 位移比例 0.10 / 100 秒，不含质量评测 |
| 权重并行加载 | `{parallel_loading}` / {parallel_workers} workers；只调整模型载入实现 |
| 准确率任务 | ARC-C、ARC-E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 运行标签 | `{out.name}` |

## 实验结果

- 运行终态：`{status}`；候选 runner 用时 {elapsed} 秒（上限 {cap} 秒）。
- 实际替换块：`{accepted}`。
- 修复峰值 CUDA allocated：{peak_gib}。
{chr(10).join(result_lines)}

## 结果文件

- 候选构造收据：`{screen_path}`
- 质量结果：`{quality_path if quality_path.is_file() else '未生成（超时或无质量终态）'}`
- 原始运行目录：`{out}`
"""
Path(report).write_text(text, encoding="utf-8")
PY
