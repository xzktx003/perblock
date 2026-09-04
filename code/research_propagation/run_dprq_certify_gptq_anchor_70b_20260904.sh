#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo "usage: $0 ANCHOR_MODEL CANDIDATE_MODEL FP_MODEL MODEL_TAG PHYSICAL_GPU_ID" >&2
  exit 2
fi

ANCHOR=$1
CANDIDATE=$2
FP_MODEL=$3
MODEL_TAG=$4
GPU_ID=$5
RUN_STAMP=${PERBLOCK_RUN_STAMP:-$(date +%Y%m%d-%H%M%S)}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w3_dprq_gptq_anchor_certified_${RUN_STAMP}"
FINAL_MODEL="$RESULT_ROOT/model"

for path in "$ANCHOR" "$CANDIDATE" "$FP_MODEL"; do
  if [[ ! -f "$path/config.json" ]]; then
    echo "model config not found: $path/config.json" >&2
    exit 1
  fi
done
if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite result directory: $RESULT_ROOT" >&2
  exit 1
fi
mkdir -p "$RESULT_ROOT"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$ANCHOR" "$CANDIDATE" "$FP_MODEL" \
  "$MODEL_TAG" "$GPU_ID" "$REPO_ROOT" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
import time

output, anchor, candidate, fp_model, model_tag, gpu, repo_root = sys.argv[1:]
payload = {
    "purpose": "llama3_70b_same_bit_gptq_anchor_conditional_risk_certification",
    "model_tag": model_tag,
    "anchor": str(Path(anchor).resolve()),
    "candidate": str(Path(candidate).resolve()),
    "fp_model": str(Path(fp_model).resolve()),
    "quantization": "symmetric_integer_W3A16_group128",
    "screen": {
        "split": "wikitext-2-raw-v1:validation",
        "segment_offset": 0,
        "segments": 8,
        "min_nll_improvement": 1e-5,
        "max_anchor_margin_violation_regression": 0.01,
        "max_confident_flip_increase": 8,
    },
    "certification": {
        "split": "wikitext-2-raw-v1:validation",
        "segment_offset": 8,
        "segments": 24,
        "directions": ["conditional_forward", "conditional_reverse"],
        "min_nll_improvement": 1e-5,
        "max_anchor_margin_violation_regression": 0.001,
        "max_confident_flip_increase": 0,
        "direction_selection": "lowest_certification_nll_then_lexicographic",
    },
    "decision_reference": {
        "kind": "frozen_same_bit_gptq_anchor_top2",
        "rationale": "single-GPU 70B feasibility and direct preservation of the deployed strong reference",
        "temperature": 0.65,
        "margin_cap": 4.0,
        "fragile_threshold": 1.0,
    },
    "test_used_for_selection": False,
    "empty_set_fallback": "return GPTQ anchor unchanged",
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "repo_commit_at_start": subprocess.check_output(
        ["git", "-C", repo_root, "rev-parse", "HEAD"], text=True
    ).strip(),
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

python "$SCRIPT_DIR/screen_counterfactual_blocks.py" \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" --anchor-as-teacher \
  --anchor-loader gptqmodel --candidate-loader gptqmodel --gptq-backend torch \
  --output "$RESULT_ROOT/screen.json" --seqlen 2048 \
  --screen-segments 8 --segment-offset 0 --min-nll-improvement 1e-5 \
  --max-margin-violation-regression 0.01 --max-confident-flip-increase 8 \
  --temperature 0.65 --margin-cap 4.0 --fragile-threshold 1.0 \
  --device cuda:0 --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/screen.log"

for direction in forward reverse; do
  python "$SCRIPT_DIR/select_counterfactual_blocks.py" \
    --anchor "$ANCHOR" --candidate "$CANDIDATE" --anchor-as-teacher \
    --anchor-loader gptqmodel --candidate-loader gptqmodel --gptq-backend torch \
    --output-dir "$RESULT_ROOT/${direction}_not_materialized" \
    --selection-output "$RESULT_ROOT/certify_${direction}.json" --skip-save-model \
    --seqlen 2048 --selection-segments 24 --selection-segment-offset 8 \
    --candidate-blocks-file "$RESULT_ROOT/screen.json" \
    --min-nll-improvement 1e-5 --max-margin-violation-regression 0.001 \
    --max-confident-flip-increase 0 --temperature 0.65 --margin-cap 4.0 \
    --fragile-threshold 1.0 --selection-mode "conditional_${direction}" \
    --device cuda:0 --dtype bfloat16 \
    2>&1 | tee "$RESULT_ROOT/certify_${direction}.log"
done

python - "$RESULT_ROOT/certify_forward.json" "$RESULT_ROOT/certify_reverse.json" \
  "$RESULT_ROOT/selected_certification.json" <<'PY'
import json
from pathlib import Path
import sys

forward_path, reverse_path, output = map(Path, sys.argv[1:])
candidates = {
    "conditional_forward": json.loads(forward_path.read_text(encoding="utf-8")),
    "conditional_reverse": json.loads(reverse_path.read_text(encoding="utf-8")),
}
direction, selected = min(
    candidates.items(), key=lambda item: (float(item[1]["final_nll"]), item[0])
)
payload = {
    "selection_split": "wikitext-2-raw-v1:validation",
    "test_metrics_used": False,
    "direction": direction,
    "anchor": selected["anchor"],
    "candidate": selected["candidate"],
    "accepted_blocks": selected["accepted_blocks"],
    "initial_risk": selected["initial_risk"],
    "final_risk": selected["final_risk"],
    "initial_nll": selected["initial_nll"],
    "final_nll": selected["final_nll"],
    "relative_validation_ppl_improvement": selected["relative_ppl_improvement"],
    "all_directions": {
        name: {
            "accepted_blocks": value["accepted_blocks"],
            "final_nll": value["final_nll"],
            "final_risk": value["final_risk"],
        }
        for name, value in candidates.items()
    },
}
output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2))
PY

python "$SCRIPT_DIR/compose_gptq_blocks.py" \
  --anchor "$ANCHOR" --candidate "$CANDIDATE" \
  --selection "$RESULT_ROOT/selected_certification.json" \
  --output-dir "$FINAL_MODEL" --manifest "$RESULT_ROOT/composition.json" \
  2>&1 | tee "$RESULT_ROOT/composition.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$FINAL_MODEL" --output "$RESULT_ROOT/wikitext2_ppl_full.json" \
  --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 \
  --loader gptqmodel --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$FINAL_MODEL" --model-key "${MODEL_TAG}_w3_dprq_gptq_anchor_certified" \
  --output "$RESULT_ROOT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 \
  --batch-size 1 --loader gptqmodel --gptq-backend torch \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python "$REPO_ROOT/code/public_baselines/audit_effective_bitwidth.py" \
  --reference-model "$FP_MODEL" --method DPRQ-GPTQ-anchor-W3A16-G128-symmetric \
  --bits 3 --group-size 128 --scale-bits 16 --zero-bits 0 --residual-bits 16 \
  --packed-model "$FINAL_MODEL" --output "$RESULT_ROOT/effective_bitwidth.json" \
  2>&1 | tee "$RESULT_ROOT/effective_bitwidth.log"

python - "$RESULT_ROOT" "$ANCHOR" "$CANDIDATE" <<'PY'
import json
from pathlib import Path
import shutil
import sys
import time

root = Path(sys.argv[1]).resolve()
anchor = Path(sys.argv[2]).resolve()
candidate = Path(sys.argv[3]).resolve()
tasks = json.loads((root / "six_tasks_full.json").read_text())
if not tasks.get("complete") or int(tasks.get("completed_tasks", 0)) != 6:
    raise SystemExit("six-task evaluation is incomplete")
bits = json.loads((root / "effective_bitwidth.json").read_text())
packed_bits = float(bits["packed_checkpoint"]["effective_average_bits"])
algorithmic_bits = float(bits["algorithmic"]["effective_average_bits"])
if not (0 <= packed_bits - algorithmic_bits <= 0.1):
    raise SystemExit("final checkpoint has unexpected packed-bit overhead")
ppl = float(json.loads((root / "wikitext2_ppl_full.json").read_text())["perplexity"])
macro = float(tasks["macro_average_accuracy"])
quality = {
    "passed": True,
    "ppl": ppl,
    "six_task_macro": macro,
    "six_tasks_complete": True,
    "algorithmic_average_bits": algorithmic_bits,
    "packed_average_bits": packed_bits,
}
(root / "quality_gate.json").write_text(json.dumps(quality, indent=2) + "\n")

results_root = (root.parent).resolve()
removed = []
for target, kind in ((anchor, "GPTQ certification anchor"), (candidate, "DPRQ candidate")):
    if target.parent.parent != results_root:
        raise SystemExit(f"refusing cleanup outside result/model layout: {target}")
    if target.name != "model" or not list(target.glob("*.safetensors")):
        raise SystemExit(f"refusing cleanup of incomplete checkpoint: {target}")
    size = sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
    shutil.rmtree(target)
    removed.append({"path": str(target), "kind": kind, "removed_bytes": size})
(root / "checkpoint_cleanup.json").write_text(
    json.dumps(
        {
            "removed": removed,
            "recoverable": False,
            "reason": "final composed checkpoint passed PPL, six-task, and packed-bit gates",
        },
        indent=2,
    )
    + "\n"
)
protocol_path = root / "run_protocol.json"
protocol = json.loads(protocol_path.read_text())
protocol.update(
    {
        "selected_certification": json.loads((root / "selected_certification.json").read_text()),
        "quality_gate": quality,
        "checkpoint_cleanup": json.loads((root / "checkpoint_cleanup.json").read_text()),
        "completed_at_unix": time.time(),
        "completed": True,
    }
)
protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
print(json.dumps(quality, indent=2))
PY

echo "completed: $RESULT_ROOT"
