#!/usr/bin/env bash
set -Eeuo pipefail

# Args: six or eight physical GPUs, timestamp, completed AutoRound anchor, beta, gamma.
GPU_LIST=${1:?comma-separated physical GPU IDs required}
STAMP=${2:?timestamp required}
ANCHOR=${3:?completed AutoRound checkpoint required}
FUSED_BETA=${4:-0.4125}
FUSED_GAMMA=${5:-0.6875}
IFS=, read -r -a GPU_IDS <<< "$GPU_LIST"
if (( ${#GPU_IDS[@]} != 6 && ${#GPU_IDS[@]} != 8 )) || [[ "$(IFS=,; echo "${GPU_IDS[*]}")" != "$GPU_LIST" ]]; then
  echo "provide six or eight distinct physical GPU IDs" >&2
  exit 2
fi
if [[ $(printf '%s\n' "${GPU_IDS[@]}" | sort -u | wc -l) -ne 6 ]]; then
  echo "GPU IDs must be unique" >&2
  exit 2
fi
for gpu in "${GPU_IDS[@]}"; do
  case "$gpu" in 0|1|2|3|4|5|6|7) ;; *) echo "GPU $gpu is outside server-28's 0..7 allocation" >&2; exit 2 ;; esac
done

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
RESEARCH_ROOT="$CODE_ROOT/research_propagation"
RESULT_ROOT="$RESEARCH_ROOT/results/feishu_gaps_20261021"
LABEL="llama31_70b_instruct_spcr_e13_main_seed42_$STAMP"
OUT="$RESULT_ROOT/$LABEL"
REPORT="$PROJECT_ROOT/report/${LABEL}_实验报告.md"
SOURCE=/data01/home/zukang.xu/.cache/models/Meta-Llama-3.1-70B-Instruct-HF
ROLE_MANIFEST="$RESEARCH_ROOT/configs/data_roles/llama31_70b_instruct_spcr_roles_seed42_$STAMP.json"
SELECTOR_ROOT="$OUT/selector"
PROBE_DIR="$SELECTOR_ROOT/train_probe"
SELECTOR="$SELECTOR_ROOT/llama31_70b_instruct_rc2a_ace_selector.json"
FREEZE_MANIFEST="$SELECTOR_ROOT/freeze_manifest.json"
C4_ARROW=/data01/home/zukang.xu/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
ANCHOR_SHARD_GPUS=$((${#GPU_IDS[@]} / 2))
SOURCE_SHARD_GPUS=$((${#GPU_IDS[@]} - ANCHOR_SHARD_GPUS))
SOURCE_SHARD_MEMORY_GIB=50
QUALITY_MAX_MEMORY_PER_GPU=20GiB

[[ ! -e "$OUT" && ! -e "$REPORT" ]] || { echo "refusing to reuse output or report" >&2; exit 2; }
[[ -s "$SOURCE/config.json" && -s "$SOURCE/tokenizer.json" ]] || { echo "missing Llama70 source/config/tokenizer" >&2; exit 2; }
[[ -s "$ANCHOR/config.json" && -s "$ANCHOR/model.safetensors.index.json" ]] || { echo "missing completed Llama70 AutoRound checkpoint" >&2; exit 2; }
[[ -s "$C4_ARROW" ]] || { echo "missing cached C4 validation data" >&2; exit 2; }
mkdir -p "$OUT" "$SELECTOR_ROOT" "$(dirname "$ROLE_MANIFEST")" "$RESULT_ROOT/logs"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES="$GPU_LIST"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PERBLOCK_SOURCE_SHARD_MEMORY_GIB="$SOURCE_SHARD_MEMORY_GIB"
export PYTHONPATH="$RESEARCH_ROOT/threadcap_site_20261021:$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$RESEARCH_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"

START_EPOCH=$(date +%s)
printf 'status=running\nlabel=%s\nmodel=%s\nanchor=%s\ngpu_ids=%s\nstarted_at=%s\n' \
  "$LABEL" "$SOURCE" "$ANCHOR" "$GPU_LIST" "$(date --iso-8601=seconds)" > "$OUT/RUNNING.txt"
"$PYTHON" - "$SOURCE" "$ANCHOR" "$ROLE_MANIFEST" "$SELECTOR" "$GPU_LIST" "$FUSED_BETA" "$FUSED_GAMMA" <<'PY'
import json
import sys
from pathlib import Path

source, anchor, roles, selector = map(Path, sys.argv[1:5])
gpu_list, beta, gamma = sys.argv[5:]
source_config = json.loads((source / "config.json").read_text())
anchor_config = json.loads((anchor / "config.json").read_text())
assert source_config.get("model_type") == "llama" and anchor_config.get("model_type") == "llama"
assert int(source_config.get("num_hidden_layers", 0)) == 80
assert int(anchor_config.get("num_hidden_layers", 0)) == 80
assert roles.parent.is_dir() and selector.parent.is_dir()
assert gpu_list and beta and gamma
PY

"$PYTHON" -u "$RESEARCH_ROOT/data_role_manifest.py" \
  --tokenizer "$SOURCE" --output "$ROLE_MANIFEST" \
  --source-segments 4 --source-pool-segments 16 --seed 42 --split-seed 42

# Freeze an 80-layer, train-only selector before constructing any candidate.
"$PYTHON" -u -m research_propagation.probe_lcg_reachable_descent_cone \
  --source "$SOURCE" --anchor "$ANCHOR" --output "$PROBE_DIR" \
  --segments 4 --seqlen 512 --selected-count 80 --selection-method lcg \
  --bits 3 --group-size 128 --source-shard-gpus "$SOURCE_SHARD_GPUS" \
  --source-shard-memory-gib "$SOURCE_SHARD_MEMORY_GIB" --anchor-shard-gpus "$ANCHOR_SHARD_GPUS" \
  --trust-remote-code > "$SELECTOR_ROOT/train_probe.log" 2>&1

"$PYTHON" -u "$RESEARCH_ROOT/select_rc2a_anytime_policy.py" \
  --probe "$PROBE_DIR/probe.json" --output "$SELECTOR" \
  --soft-budget 3 --hard-budget 4 --confidence-z 1.0 \
  --residual-weight 1.0 --curvature-weight 2.0 \
  > "$SELECTOR_ROOT/selector.log" 2>&1

"$PYTHON" - "$PROBE_DIR/probe.json" "$SELECTOR" "$ROLE_MANIFEST" "$FREEZE_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

probe_path, selector_path, roles_path, output = map(Path, sys.argv[1:])
probe = json.loads(probe_path.read_text())
selector = json.loads(selector_path.read_text())
roles = json.loads(roles_path.read_text())
queue = selector.get("ordered_acquisition_queue")
assert selector.get("depth") == 80 and selector.get("fold_count") == 4
assert selector.get("selection_split") == "train"
assert selector.get("heldout_or_test_read") is False
assert selector.get("quality_metrics_read") is False
assert isinstance(queue, list) and len(queue) == 4 and len(set(queue)) == 4
assert all(isinstance(block, int) and 0 <= block < 80 for block in queue)
assert roles.get("seed") == roles.get("split_seed") == 42
payload = {
    "method": "Llama3.1-70B-Instruct-RC2A-ACE-fused-SPCR-train-selector-v1",
    "model": "Llama3.1-70B-Instruct", "source": probe["source"], "anchor": probe["anchor"],
    "depth": selector["depth"], "fold_count": selector["fold_count"],
    "probe": str(probe_path.resolve()), "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
    "selector": str(selector_path.resolve()), "selector_sha256": hashlib.sha256(selector_path.read_bytes()).hexdigest(),
    "data_role_manifest": str(roles_path.resolve()),
    "data_role_manifest_sha256": hashlib.sha256(roles_path.read_bytes()).hexdigest(),
    "ordered_acquisition_queue": queue,
    "initial_exploitation_blocks": selector["initial_exploitation_blocks"],
    "reserved_exploration_blocks": selector["reserved_exploration_blocks"],
    "candidate_budget": 4, "probe_configuration": probe["configuration"],
    "quality_metrics_read": False, "heldout_or_test_read": False,
    "seed": roles["seed"], "split_seed": roles["split_seed"],
}
output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"queue": queue, "exploitation": payload["initial_exploitation_blocks"],
                  "reserve": payload["reserved_exploration_blocks"]}, ensure_ascii=False))
PY

# GPU_LIST is anchor shards first and source shards second for the fused runner.
printf 'gpu_list=%s\nanchor_gpus=%s\nsource_gpus=%s\nfused_beta=%s\nfused_gamma=%s\nseed=42\ncandidate_budget=4\nprobe_seqlen=512\nprobe_depth=80\nsource_shard_memory_gib=%s\nquality_max_memory_per_gpu=%s\n' \
  "$GPU_LIST" "$ANCHOR_SHARD_GPUS" "$SOURCE_SHARD_GPUS" "$FUSED_BETA" "$FUSED_GAMMA" \
  "$SOURCE_SHARD_MEMORY_GIB" "$QUALITY_MAX_MEMORY_PER_GPU" > "$OUT/config.txt"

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

SCREEN_SUMMARY="$OUT/run/exact/$LABEL/result_summary.json"
[[ -s "$SCREEN_SUMMARY" ]] || { echo "SPCR screen produced no result summary" >&2; exit 1; }
cp "$SCREEN_SUMMARY" "$OUT/screen_result_summary.json"

QUALITY_EXIT=0
if "$PYTHON" -u "$RESEARCH_ROOT/run_budget_control_quality.py" \
  --source "$SOURCE" --anchor "$ANCHOR" --source-run-dir "$OUT/run" \
  --lane "$LABEL" --run-dir "$OUT/quality" --c4-arrow "$C4_ARROW" \
  --model-key llama31_70b_instruct_spcr_e13_w3a16g128 \
  --bitwidth-method "Llama3.1-70B-Instruct-SPCR-E13-beta${FUSED_BETA}-gamma${FUSED_GAMMA}-W3A16-G128" \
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

if [[ "$QUALITY_STATUS" == complete ]]; then
  FINAL_MODEL="$OUT/quality/quality/final/model"
  "$PYTHON" -u "$PROJECT_ROOT/code/research_propagation/evaluate_llama8_tasks.py" \
    --model "$FINAL_MODEL" --model-key llama31_70b_instruct_spcr_e13 \
    --output "$OUT/quality/eight_tasks_full.json" --device cuda:0 \
    --device-map auto --max-memory-per-gpu "$QUALITY_MAX_MEMORY_PER_GPU" \
    --batch-size 1 --dtype bfloat16 > "$OUT/quality/eight_tasks.log" 2>&1
  "$PYTHON" -u "$PROJECT_ROOT/code/research_propagation/evaluate_ifeval_lm_eval_cached_20261023.py" \
    --model "$FINAL_MODEL" --model-key llama31_70b_instruct_spcr_e13 \
    --condition "Llama3.1-70B-Instruct SPCR-E13" --output "$OUT/quality/ifeval.json" \
    --device cuda:0 --device-map auto --max-memory-per-gpu "$QUALITY_MAX_MEMORY_PER_GPU" \
    --batch-size 1 --dtype bfloat16 > "$OUT/quality/ifeval.log" 2>&1
  "$PYTHON" -u "$PROJECT_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
    --reference-model "$SOURCE" --method "SPCR-E13 W3A16/G128" --bits 3 \
    --group-size 128 --scale-bits 16 --zero-bits 0 --packed-model "$FINAL_MODEL" \
    --output "$OUT/quality/effective_bitwidth.json" > "$OUT/quality/effective_bitwidth.log" 2>&1
fi

END_EPOCH=$(date +%s)
"$PYTHON" - "$OUT" "$REPORT" "$LABEL" "$SOURCE" "$ANCHOR" "$ROLE_MANIFEST" "$GPU_LIST" "$STAMP" "$QUALITY_STATUS" "$FUSED_BETA" "$FUSED_GAMMA" "$((END_EPOCH-START_EPOCH))" <<'PY'
import json
import sys
from pathlib import Path

(root, report_path, label, source, anchor, roles, gpu_list, stamp, status,
 beta, gamma, wall_seconds) = map(str, sys.argv[1:])
root = Path(root)
quality = json.loads((root / "quality/result_summary.json").read_text())
screen = json.loads((root / "screen_result_summary.json").read_text())
freeze = json.loads((root / "selector/freeze_manifest.json").read_text())
result = {
    "status": status, "model": source, "anchor": anchor,
    "method": "SPCR-E13 fused W3A16/G128", "bits": 3, "group_size": 128,
    "seed": 42, "beta": float(beta), "gamma": float(gamma),
    "data_role_manifest": roles, "gpu_ids": [int(x) for x in gpu_list.split(",")],
    "selector_queue": freeze["ordered_acquisition_queue"],
    "screen_selected_blocks": screen.get("exact_selected_blocks", []),
    "accepted_blocks": quality.get("accepted_blocks", []),
    "wikitext2_test_ppl": quality.get("wikitext2_ppl"),
    "c4_validation_128x2048_ppl": quality.get("c4_ppl_128x2048"),
    "six_task_macro_average": quality.get("six_task_macro"),
    "result_root": str(root.resolve()), "wall_seconds": int(wall_seconds),
}
if status == "complete":
    tasks = json.loads((root / "quality/eight_tasks_full.json").read_text())
    ifeval = json.loads((root / "quality/ifeval.json").read_text())
    bits = json.loads((root / "quality/effective_bitwidth.json").read_text())
    assert tasks.get("complete") is True and int(tasks.get("completed_tasks", 0)) == 8
    assert ifeval.get("complete") is True
    result.update({
        "eight_task_macro_average": tasks["macro_average_accuracy"],
        "eight_task_metrics": tasks["task_metrics"],
        "ifeval_table_score_percent": ifeval["table_score_percent"],
        "effective_bits": bits["packed_checkpoint"]["effective_average_bits"],
    })
(root / "result_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")

if status == "complete":
    tasks = result["eight_task_metrics"]
    labels = {
        "arc_challenge": "ARC-Challenge (acc_norm)", "arc_easy": "ARC-Easy (acc_norm)",
        "hellaswag": "HellaSwag (acc_norm)", "lambada_openai": "LAMBADA (acc)",
        "piqa": "PIQA (acc)", "boolq": "BoolQ (acc)", "mmlu": "MMLU (acc)",
        "winogrande": "WinoGrande (acc)",
    }
    task_rows = "\n".join(
        f"| {label} | {100*float(tasks[key]['primary_score']):.4f}% |" for key, label in labels.items()
    )
    metrics = f"""| WikiText-2 test PPL↓ | {float(result['wikitext2_test_ppl']):.6f} |
| C4 validation PPL (128×2048)↓ | {float(result['c4_validation_128x2048_ppl']):.6f} |
{task_rows}
| 八任务宏平均↑ | {100*float(result['eight_task_macro_average']):.4f}% |
| IFEval strict accuracy↑ | {float(result['ifeval_table_score_percent']):.4f}% |
| 打包有效位宽(bit/param) | {float(result['effective_bits']):.4f} |"""
else:
    metrics = f"SPCR 质量状态：{status}；CIRS未给出可评测的完整候选，质量指标留空。"

text = f'''# {label} 实验报告

## 实验目的

补齐飞书主表 Llama3.1-70B-Instruct 的 AutoRound 锚点配对 SPCR 结果，检验在固定 W3A16/G128 量化锚点上，以全深度候选选择和融合输出反馈进行块级修复是否改善质量。

## 实验原理

在冻结的 AutoRound W3A16/G128 锚点上，对80个decoder block逐层计算训练折候选签名。RC2A-ACE按训练折LCB排序形成4块候选队列（软预算3、硬预算4）；随后使用四折源重建信号与锚点任务梯度构造融合目标，按固定预算训练候选，并以独立候选验证和CIRS作最终接受判据。只有CIRS接受的最终打包模型进入质量评测。

## 实验步骤

1. 校验 BF16 源模型、AutoRound 检查点的 Llama 架构与80层结构。
2. 基于 seed42 数据角色生成训练清单；使用训练数据完成全80层 selector 探测并冻结队列与哈希回执。
3. 在物理 GPU {gpu_list} 上运行 β={beta}、γ={gamma} 的 SPCR-E13；锚点与源模型各分片至 {len(gpu_list.split(',')) // 2} 张卡。
4. 通过 CIRS 后评估 WikiText-2 test、C4 validation 128×2048、八项 lm-eval zero-shot 与 IFEval，并审计打包有效位宽。
5. 保存selector、冻结清单、运行配置、逐阶段日志、JSON结果和本报告。

## 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Llama3.1-70B-Instruct，80层 |
| 锚点 | 完整 AutoRound symmetric W3A16/G128 |
| 候选选择 | RC2A-ACE，训练折全深度探测，软/硬预算3/4，z=1，残差权重1，曲率权重2 |
| SPCR | E13 fused-band，β={beta}，γ={gamma}，ν=1，T=0.65，top-k=64 |
| 校准角色 | Pile-10k train source reconstruction 4×2048；WikiText-2 raw validation task/screen/final 分别4/8/24×2048；seed42 |
| 多卡布局 | 物理 GPU {gpu_list}；AutoRound锚点与BF16源模型各分片至 {len(gpu_list.split(',')) // 2} 张卡；每张源分片显存上限50 GiB |
| selector探测 | Pile-10k train与WikiText-2 train，各4×512；全80层；不读取验证或测试数据 |
| 评测集 | WikiText-2 test、C4 validation 128×2048；lm-eval八任务；IFEval单列 |
| 评测工具 | `run_budget_control_quality.py`、`evaluate_llama8_tasks.py`（lm-eval {tasks.get('lm_eval_version', 'unknown')}）、`evaluate_ifeval_lm_eval_cached_20261023.py`、`audit_effective_bitwidth.py` |
| 运行耗时 | {wall_seconds} 秒 |

## 实验结果

{metrics}

## 结果文件

- 汇总：`{root / 'result_summary.json'}`
- selector队列：`{root / 'selector/llama31_70b_instruct_rc2a_ace_selector.json'}`
- selector冻结回执：`{root / 'selector/freeze_manifest.json'}`
- 质量摘要：`{root / 'quality/result_summary.json'}`
- 完整运行目录：`{root}`
'''
Path(report_path).write_text(text, encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False))
PY

printf 'status=completed\nquality_status=%s\ncompleted_at=%s\nresult_root=%s\nreport=%s\n' \
  "$QUALITY_STATUS" "$(date --iso-8601=seconds)" "$OUT" "$REPORT" > "$OUT/COMPLETED.txt"
rm -f "$OUT/RUNNING.txt"
