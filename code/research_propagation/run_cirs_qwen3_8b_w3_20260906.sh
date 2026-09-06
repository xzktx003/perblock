#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
MODEL_NAME=${CIRS_MODEL_NAME:-Qwen3-8B}
MODEL_SLUG=${CIRS_MODEL_SLUG:-qwen3_8b}
SOURCE_MODEL=${CIRS_SOURCE_MODEL:-/data01/datasets/Qwen3-8B}
ANCHOR_LABEL=${CIRS_ANCHOR_LABEL:-AutoRound}
ANCHOR_ROOT=${CIRS_ANCHOR_ROOT:-$BASE_ROOT/qwen3_8b_w3_autoround_full_128x2048_i200_20260825}
CANDIDATE_LABEL=${CIRS_CANDIDATE_LABEL:-QDQ}
CANDIDATE_ROOT=${CIRS_CANDIDATE_ROOT:-$BASE_ROOT/qwen3_8b_w3_qdq_full_128x2048_i200_20260825}
COMPETITOR_LABEL=${CIRS_COMPETITOR_LABEL:-DPRQ}
COMPETITOR_ROOT=${CIRS_COMPETITOR_ROOT:-$BASE_ROOT/qwen3_8b_w3_dprq_packed_audit_20260906-112731}
ANCHOR_BITWIDTH=${CIRS_ANCHOR_BITWIDTH:-$ANCHOR_ROOT/effective_bitwidth.json}
COMPETITOR_BITWIDTH=${CIRS_COMPETITOR_BITWIDTH:-$COMPETITOR_ROOT/effective_bitwidth.json}
LAYER_COUNT=${CIRS_LAYER_COUNT:-36}
SHORTLIST_SIZE=${CIRS_SHORTLIST_SIZE:-$LAYER_COUNT}
if (( SHORTLIST_SIZE > LAYER_COUNT )); then
  echo "CIRS_SHORTLIST_SIZE cannot exceed CIRS_LAYER_COUNT" >&2
  exit 2
fi
PAIR_COUNT=$((SHORTLIST_SIZE * (SHORTLIST_SIZE - 1) / 2))
ANCHOR="$ANCHOR_ROOT/model"
CANDIDATE="$CANDIDATE_ROOT/model"
RUN_STAMP=$(date +%Y%m%d-%H%M%S)
RESULT_ROOT="$BASE_ROOT/${MODEL_SLUG}_w3_cirs_finite_8x24_$RUN_STAMP"
RAW_SELECTION="$RESULT_ROOT/interaction_risk_selection.json"
FINAL_SELECTION="$RESULT_ROOT/finite_resolution_selection.json"
MODEL_DIR="$RESULT_ROOT/model"
REPORT_PATH="$REPO_ROOT/report/cirs_${MODEL_SLUG}_w3_finite_$RUN_STAMP.md"
START_UNIX=$(date +%s)

for required in \
  "$SOURCE_MODEL/config.json" \
  "$ANCHOR/config.json" \
  "$CANDIDATE/config.json" \
  "$ANCHOR_ROOT/wikitext2_ppl_full.json" \
  "$ANCHOR_ROOT/six_tasks_full.json" \
  "$ANCHOR_BITWIDTH" \
  "$COMPETITOR_ROOT/wikitext2_ppl_full.json" \
  "$COMPETITOR_ROOT/six_tasks_full.json" \
  "$COMPETITOR_BITWIDTH"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - \
  "$RESULT_ROOT/run_protocol.json" "$GPU_ID" "$RUN_STAMP" "$MODEL_NAME" \
  "$ANCHOR_LABEL" "$CANDIDATE_LABEL" "$COMPETITOR_LABEL" "$LAYER_COUNT" \
  "$SHORTLIST_SIZE" "$PAIR_COUNT" <<'PY'
import json
import sys
from pathlib import Path

(
    output,
    gpu,
    run_stamp,
    model,
    anchor_label,
    candidate_label,
    competitor_label,
    layer_count,
    shortlist_size,
    pair_count,
) = sys.argv[1:]
payload = {
    "purpose": f"test whether finite-resolution CIRS improves a strong {model} W3 anchor",
    "run_stamp": run_stamp,
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "model": model,
    "anchor_method": anchor_label,
    "candidate_method": candidate_label,
    "comparison_method": competitor_label,
    "quantization": "integer W3A16/G128 with format-specific packed zero metadata",
    "screen": "WikiText-2 validation segments 0:8",
    "certification": "WikiText-2 validation segments 8:32",
    "test": "WikiText-2 raw test at seqlen 2048 plus six zero-shot tasks",
    "test_metrics_used_for_selection": False,
    "search": {
        "model_layer_count": int(layer_count),
        "singleton_measurements": int(layer_count),
        "shortlist": int(shortlist_size),
        "measured_pairs": int(pair_count),
        "max_set_size": 12,
        "beam_width": 256,
        "exact_screen_candidates": 36,
    },
    "finite_resolution_confidence": 0.95,
    "trainable_parameters": 0,
    "seed_ablation": False,
    "intermediate_strict_checkpoint_saved": False,
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/select_interaction_risk_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --teacher "$SOURCE_MODEL" \
  --output-dir "$RESULT_ROOT/strict_checkpoint_not_materialized" \
  --selection-output "$RAW_SELECTION" \
  --skip-save-model \
  --seqlen 2048 \
  --screen-segments 8 \
  --certification-segments 24 \
  --shortlist-size "$SHORTLIST_SIZE" \
  --max-set-size 12 \
  --beam-width 256 \
  --exact-screen-candidates 36 \
  --min-nll-improvement 1e-5 \
  --max-margin-violation-regression 0 \
  --max-confident-flip-increase 0 \
  --device cuda:0 \
  --dtype bfloat16 \
  >"$RESULT_ROOT/selection.log" 2>&1

python "$SCRIPT_DIR/certify_finite_resolution_risk.py" \
  --input "$RAW_SELECTION" \
  --output "$FINAL_SELECTION" \
  --confidence-delta 0.05 \
  --margin-cap 4.0 \
  --min-nll-improvement 1e-5 \
  >"$RESULT_ROOT/certification.log" 2>&1

python "$SCRIPT_DIR/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --selection "$FINAL_SELECTION" \
  --output-dir "$MODEL_DIR" \
  --manifest "$RESULT_ROOT/composition.json" \
  >"$RESULT_ROOT/composition.log" 2>&1

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  >"$RESULT_ROOT/ppl.log" 2>&1

if ! python - \
  "$RESULT_ROOT/wikitext2_ppl_full.json" \
  "$ANCHOR_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/ppl_safety_fuse.json" <<'PY'
import json
import math
import sys
from pathlib import Path

result_path, anchor_path, output_path = map(Path, sys.argv[1:])
ppl = float(json.loads(result_path.read_text())["perplexity"])
anchor = float(json.loads(anchor_path.read_text())["perplexity"])
threshold = 1.05 * anchor
passed = math.isfinite(ppl) and ppl <= threshold
output_path.write_text(
    json.dumps(
        {"passed": passed, "ppl": ppl, "anchor_ppl": anchor, "threshold": threshold},
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
raise SystemExit(0 if passed else 1)
PY
then
  python - "$MODEL_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

model = Path(sys.argv[1]).resolve()
if model.name != "model" or "_w3_cirs_finite_" not in str(model.parent):
    raise SystemExit(f"refusing unsafe cleanup target: {model}")
shutil.rmtree(model)
PY
  echo "PPL safety fuse failed; failed packed checkpoint deleted" >&2
  exit 3
fi

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "${MODEL_SLUG}_w3_cirs_finite" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  >"$RESULT_ROOT/six_tasks.log" 2>&1

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method FiniteResolution-CIRS-W3A16-G128 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

END_UNIX=$(date +%s)
python - \
  "$RESULT_ROOT" "$ANCHOR_ROOT" "$COMPETITOR_ROOT" \
  "$ANCHOR_BITWIDTH" "$COMPETITOR_BITWIDTH" "$START_UNIX" "$END_UNIX" \
  "$REPORT_PATH" "$MODEL_NAME" "$ANCHOR_LABEL" "$CANDIDATE_LABEL" \
  "$COMPETITOR_LABEL" <<'PY'
import json
import math
import sys
from pathlib import Path

root, anchor_root, dprq_root, anchor_bits_path, dprq_bits_path = map(
    Path, sys.argv[1:6]
)
start, end = map(int, sys.argv[6:8])
report_path = Path(sys.argv[8])
model_name, anchor_label, candidate_label, competitor_label = sys.argv[9:13]

raw = json.loads((root / "interaction_risk_selection.json").read_text())
selection = json.loads((root / "finite_resolution_selection.json").read_text())
ppl = float(json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"])
tasks = json.loads((root / "six_tasks_full.json").read_text())
macro = float(tasks["macro_average_accuracy"])
bits = json.loads((root / "effective_bitwidth.json").read_text())
actual_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
auto_ppl = float(json.loads((anchor_root / "wikitext2_ppl_full.json").read_text())["perplexity"])
auto_tasks = json.loads((anchor_root / "six_tasks_full.json").read_text())
auto_macro = float(auto_tasks["macro_average_accuracy"])
auto_bits = float(
    json.loads(anchor_bits_path.read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)
dprq_ppl = float(json.loads((dprq_root / "wikitext2_ppl_full.json").read_text())["perplexity"])
dprq_tasks = json.loads((dprq_root / "six_tasks_full.json").read_text())
dprq_macro = float(dprq_tasks["macro_average_accuracy"])
dprq_bits = float(
    json.loads(dprq_bits_path.read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)

if not math.isfinite(ppl) or not tasks.get("complete"):
    raise SystemExit("incomplete final evaluation")
if abs(actual_bits - auto_bits) > 1e-9:
    raise SystemExit("CIRS payload bit width differs from its anchor")
if abs(actual_bits - dprq_bits) > 1e-9:
    raise SystemExit("CIRS payload bit width differs from its competitor")

screen_safe = sum(
    bool(item["exact_screen_gate"]["accepted"])
    for item in raw["exact_screen_results"]
)
gate = {
    "accepted_blocks": selection["accepted_blocks"],
    "proposed_blocks": selection["proposed_blocks"],
    "ppl": ppl,
    "six_task_macro": macro,
    "actual_average_bits": actual_bits,
    "anchor": {
        "method": anchor_label,
        "ppl": auto_ppl,
        "six_task_macro": auto_macro,
        "actual_average_bits": auto_bits,
    },
    "competitor": {
        "method": competitor_label,
        "ppl": dprq_ppl,
        "six_task_macro": dprq_macro,
        "actual_average_bits": dprq_bits,
    },
    "ppl_relative_improvement_vs_anchor": 1.0 - ppl / auto_ppl,
    "macro_change_vs_anchor_percentage_points": 100.0 * (macro - auto_macro),
    "ppl_relative_improvement_vs_competitor": 1.0 - ppl / dprq_ppl,
    "macro_change_vs_competitor_percentage_points": 100.0 * (macro - dprq_macro),
    "strict_dual_metric_win_vs_anchor": ppl < auto_ppl and macro > auto_macro,
    "strict_dual_metric_win_vs_competitor": ppl < dprq_ppl and macro > dprq_macro,
    "elapsed_seconds": end - start,
}
(root / "quality_gate.json").write_text(
    json.dumps(gate, indent=2) + "\n", encoding="utf-8"
)
protocol_path = root / "run_protocol.json"
protocol = json.loads(protocol_path.read_text())
protocol.update(
    {
        "completed": True,
        "negative_nll_interactions": raw["negative_nll_interactions"],
        "measured_pair_count": raw["measured_pair_count"],
        "exact_screen_safe": screen_safe,
        "final_selection": selection,
        "quality_gate": gate,
        "elapsed_seconds": end - start,
        "report": str(report_path),
    }
)
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

task_rows = "\n".join(
    f"| {name} | {payload['primary_score'] * 100:.4f}% |"
    for name, payload in tasks["task_metrics"].items()
)
cert_gate = selection["gate"]
report = f"""# 有限分辨率 CIRS {model_name} W3 正式实验报告

## 1. 实验目的

验证集合条件块价值与 CIRS 方法能否在 {model_name} 上改善强 {anchor_label} 锚点，并在与 {competitor_label} 完全相同的 packed W3 平均位宽下形成新的质量前沿。

## 2. 实验原理

CIRS 在屏蔽集上测量 {protocol['search']['singleton_measurements']} 个单块，再对风险排序后的 {protocol['search']['shortlist']}-block shortlist 测量 {protocol['search']['measured_pairs']} 个块对，用离散混合差分拟合二阶集合风险。候选按集合基数分层接受 {protocol['search']['exact_screen_candidates']} 次精确校验，避免大集合因高阶截断误差垄断预算；唯一冻结提案随后在互斥认证集上接受 NLL、教师 margin 与高置信翻转率的 95% 有限分辨率认证。该过程不训练参数，也不读取测试指标。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | {model_name} |
| 量化 | 整数 W3A16/G128；packed zero metadata |
| 锚点 | {anchor_label}：{anchor_root / 'model'} |
| 候选 | {candidate_label}：{raw['candidate']} |
| 屏蔽集 | WikiText-2 validation，前 8×2048 tokens |
| 认证集 | WikiText-2 validation，后 24×2048 tokens |
| 搜索 | {protocol['search']['singleton_measurements']} 个单块；shortlist={protocol['search']['shortlist']}；{protocol['search']['measured_pairs']} pairs；max-set-size=12；beam=256 |
| 精确校验 | {protocol['search']['exact_screen_candidates']} 个候选，按集合基数轮转 |
| 测试 | WikiText-2 raw test，seqlen=2048；ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 设备 | 单张物理 GPU {protocol['physical_gpu']} |
| 可训练参数 | 0 |
| 随机种子消融 | 未执行 |

## 4. 实验步骤

1. 冻结 {anchor_label} 锚点、{candidate_label} 候选和全精度教师。
2. 在屏蔽集上测量全部单块、块对与二阶集合预测。
3. 按集合基数分层执行完整模型精确校验并冻结一个提案。
4. 在互斥认证集上应用条件 Hoeffding–Azuma 有限分辨率门。
5. 仅将被接受块写回锚点，评测 PPL、六任务并审计实际 packed 位宽。

## 5. 实验结果

- 负 NLL 交互：{raw['negative_nll_interactions']}/{raw['measured_pair_count']}。
- 精确屏蔽安全候选：{screen_safe}/{len(raw['exact_screen_results'])}。
- 冻结提案：{selection['proposed_blocks']}。
- 最终接受块：{selection['accepted_blocks']}。
- 认证 NLL 改善：{cert_gate['deltas']['nll_improvement']:.9f}。
- margin 回退/分辨率：{cert_gate['deltas']['mean_margin_violation']:.9f}/{cert_gate['resolution']['margin_radius']:.9f}。
- flip-rate 回退/分辨率：{cert_gate['deltas']['confident_flip_rate']:.9f}/{cert_gate['resolution']['flip_rate_radius']:.9f}。

| 方法 | 实际平均 bit | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| {anchor_label} | {auto_bits:.6f} | {auto_ppl:.4f} | {auto_macro * 100:.4f}% |
| {competitor_label} | {dprq_bits:.6f} | {dprq_ppl:.4f} | {dprq_macro * 100:.4f}% |
| CIRS | {actual_bits:.6f} | {ppl:.4f} | {macro * 100:.4f}% |

相对 {anchor_label}：PPL 改善 {100 * (1 - ppl / auto_ppl):.4f}%，宏平均变化 {100 * (macro - auto_macro):+.4f} 个百分点。相对 {competitor_label}：PPL 改善 {100 * (1 - ppl / dprq_ppl):.4f}%，宏平均变化 {100 * (macro - dprq_macro):+.4f} 个百分点。

### 5.1 六任务明细

| 任务 | 主指标 |
|---|---:|
{task_rows}

## 6. 资源、结论与边界

- 总耗时：{end - start} 秒。
- 只保留最终 packed checkpoint；严格经验门的中间 checkpoint 未物化。
- 测试集没有参与选择或认证。
- 有限分辨率界只约束当前互斥认证流，不是任意测试分布的绝对无回退证明。
- 本实验只回答 {model_name} 迁移性；不能代替其他尺度与架构的独立验证。
"""
report_path.write_text(report, encoding="utf-8")
print(json.dumps(gate, indent=2))
print(report_path)
PY
