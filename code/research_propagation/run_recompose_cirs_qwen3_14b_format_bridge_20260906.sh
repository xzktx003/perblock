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
SOURCE_MODEL=/data01/datasets/Qwen3-14B
ANCHOR_ROOT="$BASE_ROOT/qwen3_14b_w3_tesseraq_native_pack_lsq_20260829"
CANDIDATE_ROOT="$BASE_ROOT/qwen3_14b_w3_autoround_full_128x2048_i200_20260825"
COMPETITOR_ROOT="$BASE_ROOT/qwen3_14b_w3_full_budget_pareto_bihcba_20260825"
ORIGINAL_ROOT="$BASE_ROOT/qwen3_14b_w3_cirs_finite_8x24_20260906-043858"
SELECTION="$ORIGINAL_ROOT/finite_resolution_selection.json"
RUN_STAMP=$(date +%Y%m%d-%H%M%S)
RESULT_ROOT="$BASE_ROOT/qwen3_14b_w3_cirs_pack_bridge_$RUN_STAMP"
MODEL_DIR="$RESULT_ROOT/model"
REPORT_PATH="$REPO_ROOT/report/cirs_qwen3_14b_w3_pack_bridge_$RUN_STAMP.md"
START_UNIX=$(date +%s)

for required in \
  "$SOURCE_MODEL/config.json" \
  "$ANCHOR_ROOT/model/config.json" \
  "$CANDIDATE_ROOT/model/config.json" \
  "$SELECTION" \
  "$ANCHOR_ROOT/wikitext2_ppl_full.json" \
  "$ANCHOR_ROOT/six_tasks_full.json" \
  "$ANCHOR_ROOT/effective_bitwidth.json" \
  "$COMPETITOR_ROOT/wikitext2_ppl_full.json" \
  "$COMPETITOR_ROOT/six_tasks_full.json" \
  "$COMPETITOR_ROOT/effective_bitwidth.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$GPU_ID" "$RUN_STAMP" <<'PY'
import json
import sys
from pathlib import Path

output, gpu, stamp = sys.argv[1:]
payload = {
    "purpose": "recover the frozen Qwen3-14B CIRS selection with an audited qzero format bridge",
    "run_stamp": stamp,
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "model": "Qwen3-14B",
    "selection_reused": True,
    "search_repeated": False,
    "packing_bridge": "auto_round:auto_gptq -> auto_round",
    "ppl_safety_fuse": "run six tasks only if PPL <= 1.05 * TesseraQ PPL",
    "test_metrics_used_for_selection": False,
    "trainable_parameters": 0,
    "seed_ablation": False,
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/compose_gptq_blocks.py" \
  --anchor "$ANCHOR_ROOT/model" \
  --candidate "$CANDIDATE_ROOT/model" \
  --selection "$SELECTION" \
  --output-dir "$MODEL_DIR" \
  --manifest "$RESULT_ROOT/composition.json" \
  >"$RESULT_ROOT/composition.log" 2>&1

python - "$RESULT_ROOT/composition.json" "$RESULT_ROOT/packing_bridge_audit.json" <<'PY'
import json
import sys
from pathlib import Path

manifest_path, output_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
bridge = manifest["packing_bridge"]
passed = (
    bridge["source_format"] == "auto_round:auto_gptq"
    and bridge["target_format"] == "auto_round"
    and bridge["converted_qzeros"] > 0
    and bridge["dequantized_zero_points_preserved"] is True
)
payload = {"passed": passed, **bridge}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
if not passed:
    raise SystemExit("packing bridge audit failed")
PY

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
if model.name != "model" or "qwen3_14b_w3_cirs_pack_bridge_" not in str(model.parent):
    raise SystemExit(f"refusing unsafe cleanup target: {model}")
shutil.rmtree(model)
PY
  echo "PPL safety fuse failed; failed packed checkpoint deleted" >&2
  exit 3
fi

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key qwen3_14b_w3_cirs_pack_bridge \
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
  "$RESULT_ROOT" "$ORIGINAL_ROOT" "$ANCHOR_ROOT" "$COMPETITOR_ROOT" \
  "$START_UNIX" "$END_UNIX" "$REPORT_PATH" <<'PY'
import json
import math
import sys
from pathlib import Path

root, original, anchor_root, competitor_root = map(Path, sys.argv[1:5])
start, end = map(int, sys.argv[5:7])
report_path = Path(sys.argv[7])
selection = json.loads((original / "finite_resolution_selection.json").read_text())
raw = json.loads((original / "interaction_risk_selection.json").read_text())
bridge = json.loads((root / "packing_bridge_audit.json").read_text())
ppl = float(json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"])
tasks = json.loads((root / "six_tasks_full.json").read_text())
macro = float(tasks["macro_average_accuracy"])
actual_bits = float(
    json.loads((root / "effective_bitwidth.json").read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)
anchor_ppl = float(json.loads((anchor_root / "wikitext2_ppl_full.json").read_text())["perplexity"])
anchor_macro = float(json.loads((anchor_root / "six_tasks_full.json").read_text())["macro_average_accuracy"])
anchor_bits = float(
    json.loads((anchor_root / "effective_bitwidth.json").read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)
competitor_ppl = float(
    json.loads((competitor_root / "wikitext2_ppl_full.json").read_text())["perplexity"]
)
competitor_macro = float(
    json.loads((competitor_root / "six_tasks_full.json").read_text())["macro_average_accuracy"]
)
competitor_bits = float(
    json.loads((competitor_root / "effective_bitwidth.json").read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)
if not math.isfinite(ppl) or not tasks.get("complete"):
    raise SystemExit("incomplete final evaluation")
if abs(actual_bits - anchor_bits) > 1e-9:
    raise SystemExit("CIRS payload bit width differs from its anchor")
if abs(actual_bits - competitor_bits) > 1e-9:
    raise SystemExit("CIRS payload bit width differs from its competitor")

gate = {
    "accepted_blocks": selection["accepted_blocks"],
    "ppl": ppl,
    "six_task_macro": macro,
    "actual_average_bits": actual_bits,
    "anchor_actual_average_bits": anchor_bits,
    "competitor_actual_average_bits": competitor_bits,
    "ppl_relative_improvement_vs_anchor": 1.0 - ppl / anchor_ppl,
    "macro_change_vs_anchor_percentage_points": 100.0 * (macro - anchor_macro),
    "ppl_relative_improvement_vs_competitor": 1.0 - ppl / competitor_ppl,
    "macro_change_vs_competitor_percentage_points": 100.0 * (macro - competitor_macro),
    "strict_dual_metric_win_vs_anchor": ppl < anchor_ppl and macro > anchor_macro,
    "strict_dual_metric_win_vs_competitor": ppl < competitor_ppl and macro > competitor_macro,
    "elapsed_seconds_recomposition_and_evaluation": end - start,
}
(root / "quality_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
protocol_path = root / "run_protocol.json"
protocol = json.loads(protocol_path.read_text())
protocol.update({"completed": True, "quality_gate": gate, "report": str(report_path)})
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

task_rows = "\n".join(
    f"| {name} | {payload['primary_score'] * 100:.4f}% |"
    for name, payload in tasks["task_metrics"].items()
)
cert = selection["gate"]
report = f"""# CIRS Qwen3-14B W3 打包格式桥接恢复实验报告

## 1. 实验目的

验证先前 Qwen3-14B CIRS 最终模型的质量崩塌是否来自 `qzeros` 序列化语义不匹配，并在不重用测试反馈、不重跑集合搜索的条件下恢复冻结选择 `[0, 2, 32, 38]` 的真实效果。

## 2. 实验原理

TesseraQ 锚点采用 `auto_round` 原值零点编码，AutoRound 候选采用 `auto_round:auto_gptq` 的“真实零点减 1”编码。格式桥在整数域先解包候选零点码，恢复真实零点，再按锚点格式重打包；每个张量均执行解包回环等价性检查。权重码、尺度、选块和全局推理拓扑保持不变。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-14B |
| 量化 | 整数 W3A16/G128 |
| 锚点 | TesseraQ；实际平均 {anchor_bits:.6f} bit |
| 候选 | AutoRound |
| 冻结选择 | {selection['accepted_blocks']}；复用原 8×2048 屏蔽、24×2048 认证结果 |
| 格式桥 | {bridge['source_format']} → {bridge['target_format']}；转换 {bridge['converted_qzeros']} 个张量 |
| PPL 保险丝 | PPL ≤ 1.05 × TesseraQ PPL 后才执行六任务 |
| 测试 | WikiText-2 raw test，seqlen=2048；ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 设备 | 单张物理 GPU {protocol['physical_gpu']} |
| 可训练参数 | 0 |
| 随机种子消融 | 未执行 |

## 4. 实验步骤

1. 读取此前冻结的 CIRS 选择，不修改提案或证书。
2. 将所选块的候选 `qzeros` 转成锚点编码，并逐张量验证真实零点完全一致。
3. 先评测 WikiText-2 PPL；通过预注册的 5% 保险丝后才运行六任务。
4. 审计最终 packed checkpoint 的实际平均位宽，并与锚点和 DPRQ 比较。

## 5. 实验结果

- 原搜索负交互：{raw['negative_nll_interactions']}/{raw['measured_pair_count']}。
- 冻结接受块：{selection['accepted_blocks']}。
- 认证 NLL 改善：{cert['deltas']['nll_improvement']:.9f}。
- 格式桥回环审计：通过；{bridge['converted_qzeros']} 个 `qzeros` 张量。

| 方法 | 实际平均 bit | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| TesseraQ | {anchor_bits:.6f} | {anchor_ppl:.4f} | {anchor_macro * 100:.4f}% |
| DPRQ | {competitor_bits:.6f} | {competitor_ppl:.4f} | {competitor_macro * 100:.4f}% |
| CIRS | {actual_bits:.6f} | {ppl:.4f} | {macro * 100:.4f}% |

相对 TesseraQ：PPL 变化 {100 * (1 - ppl / anchor_ppl):+.4f}%，宏平均变化 {100 * (macro - anchor_macro):+.4f} 个百分点。相对 DPRQ：PPL 变化 {100 * (1 - ppl / competitor_ppl):+.4f}%，宏平均变化 {100 * (macro - competitor_macro):+.4f} 个百分点。

### 5.1 六任务明细

| 任务 | 主指标 |
|---|---:|
{task_rows}

## 6. 资源、结论与边界

- 重组合与评测耗时：{end - start} 秒；原集合搜索没有重跑。
- 测试集没有参与原选择、认证或本次格式修复。
- 格式桥只修复表示等价性，不构成额外优化步骤；方法结论应以本次恢复后的最终指标为准。
- 有限分辨率界仍只约束原互斥认证流，不是任意测试分布的绝对无回退证明。
"""
report_path.write_text(report, encoding="utf-8")
print(json.dumps(gate, indent=2))
print(report_path)
PY
