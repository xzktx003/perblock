#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 {4b|8b} PHYSICAL_GPU_ID" >&2
  exit 2
fi

SIZE=$1
GPU_ID=$2
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE_ROOT="$SCRIPT_DIR/results"
case "$SIZE" in
  4b)
    MODEL_NAME=Qwen3-4B-Instruct-2507
    SOURCE_MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
    LEGACY_ROOT="$BASE_ROOT/qwen3_4b_w3_full_budget_bihcba_20260825"
    EXPECTED_BIT_ROOT="$BASE_ROOT/qwen3_4b_w3_finite_resolution_cirs_20260906"
    ;;
  8b)
    MODEL_NAME=Qwen3-8B
    SOURCE_MODEL=/data01/datasets/Qwen3-8B
    LEGACY_ROOT="$BASE_ROOT/qwen3_8b_w3_full_budget_pareto_bihcba_20260825"
    EXPECTED_BIT_ROOT="$BASE_ROOT/qwen3_8b_w3_autoround_full_128x2048_i200_20260825"
    ;;
  *)
    echo "unsupported model size: $SIZE" >&2
    exit 2
    ;;
esac

CHOICE="$LEGACY_ROOT/frozen_direction_choice.json"
RUN_STAMP=$(date +%Y%m%d-%H%M%S)
RESULT_ROOT="$BASE_ROOT/qwen3_${SIZE}_w3_dprq_packed_audit_$RUN_STAMP"
SELECTION="$RESULT_ROOT/frozen_selection.json"
MODEL_DIR="$RESULT_ROOT/model"
REPORT_PATH="$REPO_ROOT/report/dprq_qwen3_${SIZE}_w3_packed_audit_$RUN_STAMP.md"
START_UNIX=$(date +%s)

for required in \
  "$SOURCE_MODEL/config.json" \
  "$CHOICE" \
  "$LEGACY_ROOT/wikitext2_ppl_full.json" \
  "$LEGACY_ROOT/six_tasks_full.json" \
  "$EXPECTED_BIT_ROOT/effective_bitwidth.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing prerequisite: $required" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$CHOICE" "$SELECTION" "$RESULT_ROOT/run_protocol.json" "$GPU_ID" "$MODEL_NAME" <<'PY'
import json
import shutil
import sys
from pathlib import Path

choice_path, selection_path, protocol_path = map(Path, sys.argv[1:4])
gpu, model = sys.argv[4:]
choice = json.loads(choice_path.read_text())
source = Path(choice["selected_dir"]) / "counterfactual_selection.json"
if not source.is_file():
    raise SystemExit(f"frozen selection is missing: {source}")
shutil.copyfile(source, selection_path)
selection = json.loads(selection_path.read_text())
protocol = {
    "purpose": f"materialize and audit the frozen {model} DPRQ selection as a real packed W3 checkpoint",
    "model": model,
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "selection_reused": True,
    "test_metrics_used_for_selection": False,
    "accepted_blocks": selection["accepted_blocks"],
    "quantization": "integer W3A16/G128",
    "ppl_safety_fuse": "run six tasks only if packed PPL <= 1.05 * legacy fake-quant PPL",
    "seed_ablation": False,
}
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
PY

ANCHOR=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["anchor"])' "$SELECTION")
CANDIDATE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["candidate"])' "$SELECTION")
for required in "$ANCHOR/config.json" "$CANDIDATE/config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "missing frozen parent checkpoint: $required" >&2
    exit 1
  fi
done

python "$SCRIPT_DIR/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --selection "$SELECTION" \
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
  "$LEGACY_ROOT/wikitext2_ppl_full.json" \
  "$RESULT_ROOT/ppl_safety_fuse.json" <<'PY'
import json
import math
import sys
from pathlib import Path

result_path, legacy_path, output_path = map(Path, sys.argv[1:])
ppl = float(json.loads(result_path.read_text())["perplexity"])
legacy = float(json.loads(legacy_path.read_text())["perplexity"])
threshold = 1.05 * legacy
passed = math.isfinite(ppl) and ppl <= threshold
output_path.write_text(
    json.dumps(
        {"passed": passed, "packed_ppl": ppl, "legacy_fake_ppl": legacy, "threshold": threshold},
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
if model.name != "model" or "_w3_dprq_packed_audit_" not in str(model.parent):
    raise SystemExit(f"refusing unsafe cleanup target: {model}")
shutil.rmtree(model)
PY
  echo "packed PPL safety fuse failed; packed checkpoint deleted and legacy parents retained" >&2
  exit 3
fi

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key "qwen3_${SIZE}_w3_dprq_packed" \
  --output "$RESULT_ROOT/six_tasks_full.json" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  >"$RESULT_ROOT/six_tasks.log" 2>&1

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$SOURCE_MODEL" \
  --method DPRQ-W3A16-G128 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --packed-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/effective_bitwidth.json" \
  >"$RESULT_ROOT/effective_bitwidth.log" 2>&1

python - \
  "$RESULT_ROOT/effective_bitwidth.json" \
  "$EXPECTED_BIT_ROOT/effective_bitwidth.json" \
  "$RESULT_ROOT/bitwidth_gate.json" <<'PY'
import json
import sys
from pathlib import Path

result_path, expected_path, output_path = map(Path, sys.argv[1:])
actual = float(
    json.loads(result_path.read_text())["packed_checkpoint"]["effective_average_bits"]
)
expected = float(
    json.loads(expected_path.read_text())["packed_checkpoint"]["effective_average_bits"]
)
absolute_difference = abs(actual - expected)
passed = absolute_difference <= 1e-9
payload = {
    "passed": passed,
    "actual_average_bits": actual,
    "matched_reference_average_bits": expected,
    "absolute_difference": absolute_difference,
    "tolerance": 1e-9,
}
output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
if not passed:
    raise SystemExit("packed DPRQ bit width differs from the matched W3 reference")
PY

python - \
  "$LEGACY_ROOT" "$RESULT_ROOT/cleanup.json" "$SELECTION" "$CHOICE" <<'PY'
import json
import shutil
import sys
from pathlib import Path

legacy, output, selection, choice_path = map(Path, sys.argv[1:])
legacy = legacy.resolve()
allowed = {
    "qwen3_4b_w3_full_budget_bihcba_20260825",
    "qwen3_8b_w3_full_budget_pareto_bihcba_20260825",
}
if legacy.name not in allowed:
    raise SystemExit(f"refusing unsafe legacy cleanup root: {legacy}")
preserved_selection = legacy / "counterfactual_selection.json"
shutil.copyfile(selection, preserved_selection)
choice = json.loads(choice_path.read_text())
choice["selected_dir"] = str(legacy)
choice["packed_audit_selection_copy"] = str(selection)
choice_path.write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
targets = [legacy / name for name in ("conditional_forward", "conditional_reverse")]
missing = [str(target) for target in targets if not target.is_dir()]
if missing:
    raise SystemExit(f"expected legacy checkpoints are missing: {missing}")
removed = []
for target in targets:
    size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
    shutil.rmtree(target)
    removed.append({"path": str(target), "bytes": size, "recoverable": False})
payload = {
    "reason": "real packed DPRQ checkpoint passed PPL, six-task, and bit-width gates",
    "preserved_selection": str(preserved_selection),
    "updated_direction_choice": str(choice_path),
    "removed": removed,
    "total_removed_bytes": sum(item["bytes"] for item in removed),
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

END_UNIX=$(date +%s)
python - \
  "$RESULT_ROOT" "$LEGACY_ROOT" "$START_UNIX" "$END_UNIX" "$REPORT_PATH" \
  "$MODEL_NAME" <<'PY'
import json
import math
import sys
from pathlib import Path

root, legacy = map(Path, sys.argv[1:3])
start, end = map(int, sys.argv[3:5])
report_path = Path(sys.argv[5])
model = sys.argv[6]
selection = json.loads((root / "frozen_selection.json").read_text())
composition = json.loads((root / "composition.json").read_text())
ppl = float(json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"])
tasks = json.loads((root / "six_tasks_full.json").read_text())
macro = float(tasks["macro_average_accuracy"])
bits = float(
    json.loads((root / "effective_bitwidth.json").read_text())
    ["packed_checkpoint"]["effective_average_bits"]
)
bit_gate = json.loads((root / "bitwidth_gate.json").read_text())
legacy_ppl = float(json.loads((legacy / "wikitext2_ppl_full.json").read_text())["perplexity"])
legacy_macro = float(json.loads((legacy / "six_tasks_full.json").read_text())["macro_average_accuracy"])
cleanup = json.loads((root / "cleanup.json").read_text())
if not math.isfinite(ppl) or not tasks.get("complete"):
    raise SystemExit("incomplete packed DPRQ evaluation")
gate = {
    "ppl": ppl,
    "six_task_macro": macro,
    "actual_average_bits": bits,
    "matched_reference_average_bits": bit_gate["matched_reference_average_bits"],
    "bitwidth_absolute_difference": bit_gate["absolute_difference"],
    "legacy_fake_ppl": legacy_ppl,
    "legacy_fake_macro": legacy_macro,
    "ppl_change_vs_legacy_percent": 100.0 * (ppl / legacy_ppl - 1.0),
    "macro_change_vs_legacy_percentage_points": 100.0 * (macro - legacy_macro),
    "elapsed_seconds": end - start,
    "removed_legacy_checkpoint_bytes": cleanup["total_removed_bytes"],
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
report = f"""# {model} DPRQ 真实 packed W3 审计报告

## 1. 实验目的

将测试前冻结的 DPRQ 块集合重新物化为标准 packed W3 checkpoint，替代旧 BF16 fake-quant 评测口径，并审计真实平均位宽与重载质量。

## 2. 实验原理

从强 AutoRound 锚点出发，只复制冻结选择中的候选块 packed tensor。父模型均为 `auto_round:auto_gptq` W3/G128，组合器保持权重码、scale、zero-point 与加载格式一致。测试指标不参与选择；只有 packed PPL 通过预注册 5% 保险丝后才运行六任务。

## 3. 实验配置

| 项目 | 配置 |
|---|---|
| 模型 | {model} |
| 量化 | 整数 W3A16/G128 |
| 锚点 | {selection['anchor']} |
| 候选 | {selection['candidate']} |
| 冻结接受块 | {selection['accepted_blocks']} |
| 格式桥 | {composition['packing_bridge']['source_format']} → {composition['packing_bridge']['target_format']}；转换 {composition['packing_bridge']['converted_qzeros']} 个张量 |
| PPL | WikiText-2 raw test，seqlen=2048 |
| 准确率 | ARC-C/E、HellaSwag、LAMBADA、PIQA、WinoGrande |
| 设备 | 单张物理 GPU {protocol['physical_gpu']} |
| 随机种子消融 | 未执行 |

## 4. 实验步骤

1. 复制测试前冻结的选择 manifest，不重新搜索或调参。
2. 组合并重载标准 packed W3 checkpoint。
3. 先运行 PPL 保险丝，再运行六任务与物理 payload 位宽审计。
4. 全部门禁通过后，删除两份旧 BF16 fake-quant 条件 checkpoint。

## 5. 实验结果

| 口径 | 平均 bit | PPL↓ | 六任务宏平均↑ |
|---|---:|---:|---:|
| 旧 BF16 fake-quant（不计部署位宽） | -- | {legacy_ppl:.4f} | {legacy_macro * 100:.4f}% |
| 标准 packed DPRQ | {bits:.6f} | {ppl:.4f} | {macro * 100:.4f}% |

重载 packed checkpoint 相对旧 fake 口径：PPL 变化 {100.0 * (ppl / legacy_ppl - 1.0):+.4f}%，宏平均变化 {100.0 * (macro - legacy_macro):+.4f} 个百分点。

### 5.1 六任务明细

| 任务 | 主指标 |
|---|---:|
{task_rows}

## 6. 资源、结论与边界

- 总耗时：{end - start} 秒。
- 真实 packed checkpoint 保留；删除两份旧 fake checkpoint，共释放 {cleanup['total_removed_bytes'] / 2**30:.3f} GiB，不可恢复但可由冻结选择和父 checkpoint 重建。
- 该实验修复部署与位宽证据口径，不改变 DPRQ 选择方法。
"""
report_path.write_text(report, encoding="utf-8")
print(json.dumps(gate, indent=2))
print(report_path)
PY
