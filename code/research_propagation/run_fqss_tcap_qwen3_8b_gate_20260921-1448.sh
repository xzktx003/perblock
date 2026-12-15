#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_ID="${RUN_ID_OVERRIDE:-fqss_tcap_qwen3_8b_gate_20260921-1448}"
RUN_DIR="$PROJECT_ROOT/code/research_propagation/results/$RUN_ID"
PILOT_DIR="$RUN_DIR/pilot"
LANE_NAME="fqss_tcap"
LANE_DIR="$PILOT_DIR/$LANE_NAME"
SELECTION_DIR="$PILOT_DIR/selection"
FINAL_DIR="$RUN_DIR/final"
AGGREGATE_JSON="$RUN_DIR/experiment_result.json"
FQSS_JSON="$LANE_DIR/fqss_recall_screen.json"
EXACT_PROBE_JSON="$LANE_DIR/exact_tcap_top8_probe.json"
CANDIDATE="$LANE_DIR/combined"
LOG_FILE="$RUN_DIR/console.log"

SOURCE="/data01/datasets/Qwen3-8B"
ANCHOR="$PROJECT_ROOT/code/research_propagation/results/qwen3_8b_w3_autoround_full_128x2048_i200_20260825/model"
C4_ARROW="/data01/home/xuzk/.cache/huggingface/datasets/allenai___c4/default-c7bc8b0aefc5e48f/0.0.0/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/c4-validation.arrow"
PHYSICAL_GPU="0"
PREP_CIRS_BUDGET_SECONDS="256.001"

write_aggregate() {
  local outcome="$1"
  local reason="$2"
  local prep_seconds="${3:-null}"
  python - "$AGGREGATE_JSON" "$outcome" "$reason" "$prep_seconds" "$RUN_ID" "$RUN_DIR" "$FQSS_JSON" "$EXACT_PROBE_JSON" "$SELECTION_DIR/${LANE_NAME}_selection.json" "$FINAL_DIR" "$SOURCE" "$ANCHOR" "$C4_ARROW" "${BASH_SOURCE[0]}" <<'PY'
import json
import math
import sys
import time
from pathlib import Path

(
    output_path,
    outcome,
    reason,
    prep_seconds_raw,
    run_id,
    run_dir,
    fqss_path,
    exact_probe_path,
    selection_path,
    final_dir,
    source_path,
    anchor_path,
    c4_arrow_path,
    script_path,
) = sys.argv[1:]

def maybe_json(path: str):
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text())

def maybe_sha256(path: str):
    import hashlib
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

fqss = maybe_json(fqss_path)
exact = maybe_json(exact_probe_path)
selection = maybe_json(selection_path)
final = Path(final_dir)
try:
    prep_seconds = None if prep_seconds_raw == "null" else float(prep_seconds_raw)
except ValueError:
    prep_seconds = None

quality_files = {
    "wikitext2_ppl_full": final / "wikitext2_ppl_full.json",
    "c4_ppl_128x2048": final / "c4_ppl_128x2048.json",
    "six_tasks_full": final / "six_tasks_full.json",
    "effective_bitwidth": final / "effective_bitwidth.json",
    "candidate_effective_bitwidth": final / "candidate_effective_bitwidth.json",
    "quality_gate": final / "quality_gate.json",
}

def quality_entry(path: Path):
    if not path.is_file():
        return {"reached": False, "path": str(path.resolve()), "sha256": None, "payload": None}
    return {"reached": True, "path": str(path.resolve()), "sha256": maybe_sha256(str(path)), "payload": maybe_json(str(path))}

source_config = Path(source_path) / "config.json"
anchor_config = Path(anchor_path) / "config.json"
repo_root = Path(script_path).resolve().parents[2]
code_sources = {
    "fqss_runner": repo_root / "code/research_propagation/fqss_tcap_recall_screen.py",
    "tcap_probe": repo_root / "code/research_propagation/probe_tcap_suffix_counterfactual.py",
    "cirs_runner": repo_root / "code/research_propagation/select_sparse_pilot.py",
    "composer": repo_root / "code/research_propagation/compose_gptq_blocks.py",
    "ppl_evaluator": repo_root / "code/research_propagation/evaluate_ppl.py",
    "accuracy_evaluator": repo_root / "code/research_propagation/evaluate_six_tasks.py",
    "bitwidth_auditor": repo_root / "code/public_baselines/audit_effective_bitwidth.py",
    "protocol": repo_root / "report/fqss_tcap_qwen3_8b_protocol_20260921-1411.md",
}
payload = {
    "schema_version": "fqss_tcap_qwen3_8b_gate_aggregate_v1",
    "run_id": run_id,
    "run_dir": str(Path(run_dir).resolve()),
    "outcome": outcome,
    "status": outcome,
    "reason": reason,
    "scientific_negative_completed": outcome in {"killed_recall", "killed_exact_tcap", "killed_cost", "killed_cirs", "killed_quality"},
    "infrastructure_failure": outcome == "infrastructure_error",
    "source": str(Path(source_path).resolve()),
    "anchor": str(Path(anchor_path).resolve()),
    "c4_arrow": str(Path(c4_arrow_path).resolve()),
    "hashes": {
        "source_config_sha256": maybe_sha256(str(source_config)),
        "anchor_config_sha256": maybe_sha256(str(anchor_config)),
        "launcher_sha256": maybe_sha256(script_path),
        "code_sha256": {name: maybe_sha256(str(path)) for name, path in code_sources.items()},
        "source_weights_manifest_sha256": maybe_sha256(str(Path(source_path) / "model.safetensors.index.json")),
        "anchor_weights_manifest_sha256": maybe_sha256(str(Path(anchor_path) / "model.safetensors.index.json")),
        "fqss_json_sha256": maybe_sha256(fqss_path),
        "exact_probe_json_sha256": maybe_sha256(exact_probe_path),
        "selection_json_sha256": maybe_sha256(selection_path),
    },
    "physical_gpu": "0",
    "prep_to_cirs_wall_seconds": prep_seconds,
    "prep_to_cirs_budget_seconds": 256.001,
    "stages": {
        "fqss_recall": "passed" if fqss and fqss.get("fqss", {}).get("top8_hit_count") == 4 else ("failed" if fqss else "not_reached"),
        "exact_tcap": "failed" if outcome == "killed_exact_tcap" else ("passed" if exact and exact.get("selected_blocks") else ("failed" if exact else "not_reached")),
        "cirs": "failed" if outcome == "killed_cirs" else ("passed" if selection and selection.get("accepted_blocks") else ("failed" if selection else "not_reached")),
        "cost_gate": "passed" if prep_seconds is not None and prep_seconds <= 256.001 else ("failed" if outcome == "killed_cost" else "not_reached"),
        "quality": "failed" if outcome == "killed_quality" else ("passed" if outcome == "completed_quality" else "not_reached"),
    },
    "fqss": {
        "path": str(Path(fqss_path).resolve()),
        "sha256": maybe_sha256(fqss_path),
        "top8_blocks": None if fqss is None else fqss.get("fqss", {}).get("top8_blocks"),
        "top8_hits": None if fqss is None else fqss.get("fqss", {}).get("top8_hits"),
        "top8_hit_count": None if fqss is None else fqss.get("fqss", {}).get("top8_hit_count"),
        "top8_recall": None if fqss is None else fqss.get("fqss", {}).get("top8_recall"),
        "layer_score_count": None if fqss is None else fqss.get("layer_score_count"),
        "elapsed_probe_seconds": None if fqss is None else fqss.get("cost", {}).get("elapsed_probe_seconds"),
        "audit": None if fqss is None else fqss.get("audit"),
    },
    "exact_tcap": {
        "path": str(Path(exact_probe_path).resolve()),
        "sha256": maybe_sha256(exact_probe_path),
        "probed_blocks": None if exact is None else exact.get("configuration", {}).get("probed_blocks"),
        "selected_blocks": None if exact is None else exact.get("selected_blocks"),
        "materialized_candidate_model": None if exact is None else exact.get("materialized_candidate_model"),
        "audit": None if exact is None else exact.get("audit"),
    },
    "cirs": {
        "selection_path": str(Path(selection_path).resolve()),
        "selection_sha256": maybe_sha256(selection_path),
        "accepted_blocks": None if selection is None else selection.get("accepted_blocks"),
        "gate": None if selection is None else selection.get("gate"),
    },
    "quality": {key: quality_entry(path) for key, path in quality_files.items()},
    "completed_at_unix": time.time(),
    "scientific_gate_failures_are_completed_outputs": True,
}
Path(output_path).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"experiment_result": str(Path(output_path).resolve()), "outcome": outcome, "reason": reason}, indent=2))
PY
}

finish_audit() {
  local exit_code="$?"
  trap - EXIT
  echo "exit_code=$exit_code"
  echo "finish_local=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  exit "$exit_code"
}

record_infrastructure_error() {
  local exit_code="$?"
  trap - ERR
  if [[ "$exit_code" -ne 0 && -d "$RUN_DIR" && ! -s "$AGGREGATE_JSON" ]]; then
    write_aggregate "infrastructure_error" "unexpected_exit_${exit_code}" "null" || true
  fi
  return "$exit_code"
}

[[ ! -e "$RUN_DIR" ]] || {
  echo "refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 73
}
mkdir -p "$LANE_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1
trap finish_audit EXIT
trap record_infrastructure_error ERR

[[ -s "$SOURCE/config.json" && -s "$ANCHOR/config.json" && -s "$C4_ARROW" ]]

GPU_ROW="$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$1 == "0" {print $2 "," $3 "," $4}')"
[[ -n "$GPU_ROW" ]]
IFS=',' read -r GPU_BUS_ID GPU_USED_MIB GPU_UTIL_PCT <<< "$GPU_ROW"
[[ -n "$GPU_BUS_ID" && -n "$GPU_USED_MIB" && -n "$GPU_UTIL_PCT" ]]
[[ "$GPU_USED_MIB" -le 4096 && "$GPU_UTIL_PCT" -le 5 ]] || {
  echo "GPU0 preflight failed: memory_mib=$GPU_USED_MIB util_pct=$GPU_UTIL_PCT" >&2
  exit 74
}
GPU_COMPUTE_PIDS="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v bus="$GPU_BUS_ID" '$1 == bus {print $2 ":" $3 "MiB"}' || true)"
[[ -z "$GPU_COMPUTE_PIDS" ]] || {
  echo "GPU0 preflight found compute PIDs: $GPU_COMPUTE_PIDS" >&2
  exit 75
}
RUNNING_REPO_EXPERIMENTS="$(ps -eo args | rg "python .*research_propagation\\.(fqss_tcap_recall_screen|probe_tcap_suffix_counterfactual|select_sparse_pilot|compose_gptq_blocks|evaluate_)" | rg -v 'rg ' || true)"
[[ -z "$RUNNING_REPO_EXPERIMENTS" ]] || {
  echo "refusing to overlap another repository experiment:" >&2
  echo "$RUNNING_REPO_EXPERIMENTS" >&2
  exit 76
}

cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python -u -m research_propagation.fqss_tcap_recall_screen \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$FQSS_JSON" \
  --source-segments 4 \
  --task-segments 4 \
  --seqlen 2048 \
  --selected-count 8 \
  --topk 8 \
  --trust-remote-code \
  --cpu-preflight-only

python - <<'PY'
import torch
if torch.cuda.device_count() != 1:
    raise SystemExit(f"expected exactly one visible CUDA device, got {torch.cuda.device_count()}")
print("visible_cuda_devices=1")
PY

date '+start_local=%Y-%m-%dT%H:%M:%S%z'
echo "experiment=FQSS-TCAP Qwen3-8B gate"
echo "physical_gpu=0; only_one_visible_gpu=true"
echo "fqss_gate=top8 must recall all frozen TCAP-Synth positives [8,29,33,34]"

PREP_CIRS_START_NS="$(python - <<'PY'
import time
print(time.monotonic_ns())
PY
)"

python -u -m research_propagation.fqss_tcap_recall_screen \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$FQSS_JSON" \
  --source-segments 4 \
  --task-segments 4 \
  --seqlen 2048 \
  --selected-count 8 \
  --topk 8 \
  --trust-remote-code

SORTED_TOP8_CSV="$(python - "$FQSS_JSON" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text())
fqss = payload["fqss"]
top8 = [int(block) for block in fqss["top8_blocks"]]
hits = [int(block) for block in fqss["top8_hits"]]
if payload.get("layer_score_count") != 36:
    raise SystemExit(f"FQSS did not emit 36 layer scores: {payload.get('layer_score_count')}")
if int(fqss["top8_hit_count"]) < 4 or float(fqss["top8_recall"]) < 1.0:
    print("")
    raise SystemExit(42)
if len(top8) != 8 or len(set(top8)) != 8:
    raise SystemExit(f"FQSS top8 is not exactly eight unique blocks: {top8}")
print(",".join(str(block) for block in sorted(top8)))
PY
)" || {
  rc="$?"
  if [[ "$rc" -eq 42 ]]; then
    write_aggregate "killed_recall" "fqss_top8_recall_less_than_4_of_4" "null"
    exit 0
  fi
  exit "$rc"
}
echo "fqss_sorted_top8_blocks=$SORTED_TOP8_CSV"

python -u -m research_propagation.probe_tcap_suffix_counterfactual \
  --source "$SOURCE" \
  --anchor "$ANCHOR" \
  --output "$EXACT_PROBE_JSON" \
  --segments 4 \
  --blocks "$SORTED_TOP8_CSV" \
  --seqlen 2048 \
  --k 4 \
  --trust-remote-code \
  --materialize-selected-candidate-root "$CANDIDATE"

python - "$PILOT_DIR" "$LANE_NAME" "$SOURCE" "$ANCHOR" "$FQSS_JSON" "$EXACT_PROBE_JSON" "$CANDIDATE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

pilot = Path(sys.argv[1])
lane_name, source, anchor = sys.argv[2:5]
fqss_path, exact_path, candidate = map(Path, sys.argv[5:8])
fqss = json.loads(fqss_path.read_text())
exact = json.loads(exact_path.read_text())
fqss_top8_sorted = sorted(int(block) for block in fqss["fqss"]["top8_blocks"])
exact_blocks = [int(block) for block in exact["configuration"]["probed_blocks"]]
if exact_blocks != fqss_top8_sorted:
    raise SystemExit(f"exact TCAP probed blocks drifted from FQSS top8: {exact_blocks} != {fqss_top8_sorted}")
selected = [int(block) for block in exact["selected_blocks"]]
if exact["audit"].get("materialized_blocks") != selected or exact["audit"].get("selected_candidate_materialized") is not True:
    raise SystemExit("exact TCAP did not audit only the selected one-step candidates as materialized")
if exact.get("synthesis_replay_max_abs_gain_delta", float("inf")) > 1e-5:
    raise SystemExit("exact TCAP selected candidate replay did not reproduce frozen gains")
if selected and not (candidate / "model.safetensors.index.json").is_file():
    raise SystemExit("materialized candidate has no safetensors index")
payload = {
    "source": source,
    "anchor": anchor,
    "method": "FQSS-TCAP-top8-prefilter-plus-exact-TCAP-CIRS",
    "fqss_recall_screen": str(fqss_path.resolve()),
    "fqss_recall_screen_sha256": hashlib.sha256(fqss_path.read_bytes()).hexdigest(),
    "fqss_top8_blocks": fqss["fqss"]["top8_blocks"],
    "exact_tcap_probe": str(exact_path.resolve()),
    "exact_tcap_probe_sha256": hashlib.sha256(exact_path.read_bytes()).hexdigest(),
    "selection_frozen_before_CIRS": selected,
    "lanes": {lane_name: selected},
    "selection_rule": "FQSS top-8 must recall all frozen TCAP-Synth positives, then exact four-fold TCAP selects strict-positive top-4 by mean NLL gain minus unbiased SE",
    "candidate_generation": "exact TCAP one-step W3/QDQ candidates from four Pile-10k reconstruction folds; no 50-step parent optimizer",
}
(pilot / "manifest.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"fqss_top8": fqss["fqss"]["top8_blocks"], "exact_selected_blocks": selected, "manifest": str(pilot / "manifest.json")}, indent=2))
PY

EXACT_SELECTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["selection_frozen_before_CIRS"]))' "$PILOT_DIR/manifest.json")"
if [[ "$EXACT_SELECTED_COUNT" -eq 0 ]]; then
  write_aggregate "killed_exact_tcap" "exact_tcap_selected_no_candidate" "null"
  exit 0
fi

python -u -m research_propagation.select_sparse_pilot \
  --pilot "$PILOT_DIR" \
  --output-dir "$SELECTION_DIR" \
  --gate-mode finite_resolution \
  --confidence-delta 0.05

PREP_CIRS_SECONDS="$(python - "$PREP_CIRS_START_NS" <<'PY'
import sys
import time
start = int(sys.argv[1])
print(f"{(time.monotonic_ns() - start) / 1e9:.6f}")
PY
)"
echo "prep_to_cirs_wall_seconds=$PREP_CIRS_SECONDS"

SELECTION="$SELECTION_DIR/${LANE_NAME}_selection.json"
python - "$PREP_CIRS_SECONDS" "$PREP_CIRS_BUDGET_SECONDS" <<'PY' || {
import sys
elapsed = float(sys.argv[1])
budget = float(sys.argv[2])
if elapsed > budget:
    raise SystemExit(44)
PY
  rc="$?"
  if [[ "$rc" -eq 44 ]]; then
    write_aggregate "killed_cost" "prep_to_cirs_exceeded_256.001_seconds" "$PREP_CIRS_SECONDS"
    exit 0
  fi
  exit "$rc"
}

ACCEPTED_COUNT="$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["accepted_blocks"]))' "$SELECTION")"
if [[ "$ACCEPTED_COUNT" -eq 0 ]]; then
  write_aggregate "killed_cirs" "cirs_accepted_no_blocks" "$PREP_CIRS_SECONDS"
  exit 0
fi
ACCEPTED_HAS_BLOCK8="$(python -c 'import json,sys; print(1 if 8 in [int(x) for x in json.load(open(sys.argv[1]))["accepted_blocks"]] else 0)' "$SELECTION")"
if [[ "$ACCEPTED_HAS_BLOCK8" -ne 1 ]]; then
  write_aggregate "killed_cirs" "cirs_accepted_set_missing_block_8" "$PREP_CIRS_SECONDS"
  exit 0
fi

mkdir -p "$FINAL_DIR"
python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$CANDIDATE" \
  --method FQSS-TCAP-W3-G128-candidate \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --output "$FINAL_DIR/candidate_effective_bitwidth.json"

FINAL_MODEL="$FINAL_DIR/model"
python -m research_propagation.compose_gptq_blocks \
  --anchor "$ANCHOR" \
  --candidate "$CANDIDATE" \
  --selection "$SELECTION" \
  --output-dir "$FINAL_MODEL" \
  --manifest "$FINAL_DIR/composition_manifest.json"

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/wikitext2_ppl_full.json" \
  --dataset wikitext2 \
  --split test \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_ppl \
  --model "$FINAL_MODEL" \
  --output "$FINAL_DIR/c4_ppl_128x2048.json" \
  --dataset c4 \
  --c4-arrow "$C4_ARROW" \
  --split validation \
  --max-samples 128 \
  --seqlen 2048 \
  --dtype bfloat16

python -u -m research_propagation.evaluate_six_tasks \
  --model "$FINAL_MODEL" \
  --model-key fqss_tcap_qwen3_8b \
  --output "$FINAL_DIR/six_tasks_full.json" \
  --samples-dir "$FINAL_DIR/samples" \
  --batch-size 8 \
  --dtype bfloat16 \
  --trust-remote-code

python code/public_baselines/audit_effective_bitwidth.py \
  --reference-model "$SOURCE" \
  --packed-model "$FINAL_MODEL" \
  --method FQSS-TCAP-W3-G128 \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 3 \
  --residual-bits 16 \
  --output "$FINAL_DIR/effective_bitwidth.json"

python - "$FINAL_DIR" <<'PY' || {
import json
import sys
import time
from pathlib import Path

final = Path(sys.argv[1])
baselines = {
    "wikitext2_ppl": 11.184046,
    "c4_ppl": 16.779006,
    "six_task_macro": 0.689843,
    "effective_bits": 5.101838,
}
thresholds = {
    "ppl_rel_max": 0.01,
    "macro_abs_drop_max": 0.005,
    "effective_bits_abs_delta_max": 0.001,
}

wiki = json.loads((final / "wikitext2_ppl_full.json").read_text())
c4 = json.loads((final / "c4_ppl_128x2048.json").read_text())
six = json.loads((final / "six_tasks_full.json").read_text())
bits = json.loads((final / "effective_bitwidth.json").read_text())

expected_tasks = {
    "arc_challenge", "arc_easy", "hellaswag", "lambada_openai", "piqa", "winogrande"
}
identity_checks = {
    "wikitext2_dataset": wiki.get("dataset") == "wikitext-2-raw-v1:test",
    "wikitext2_seqlen": wiki.get("seqlen") == 2048,
    "c4_dataset": c4.get("dataset") == "allenai/c4:validation",
    "c4_seqlen": c4.get("seqlen") == 2048,
    "c4_segments": c4.get("segments") == 128,
    "c4_tokens": c4.get("tokens") == 128 * 2048,
    "six_task_complete": six.get("complete") is True,
    "six_task_completed_count": six.get("completed_tasks") == 6,
    "six_task_exact_set": set(six.get("tasks", [])) == expected_tasks
        and set(six.get("task_metrics", {})) == expected_tasks,
}
failed_identity_checks = [name for name, passed in identity_checks.items() if not passed]
if failed_identity_checks:
    raise SystemExit("quality artifact identity/completeness check failed: " + ", ".join(failed_identity_checks))

def effective_average_bits(payload):
    algorithmic = payload.get("algorithmic") or {}
    if algorithmic.get("effective_average_bits") is not None:
        return float(algorithmic["effective_average_bits"])
    packed = payload.get("packed_checkpoint") or {}
    return float(packed["effective_average_bits"])

wiki_ppl = float(wiki["perplexity"])
c4_ppl = float(c4["perplexity"])
macro = float(six["macro_average_accuracy"])
effective_bits = effective_average_bits(bits)

metrics = {
    "wikitext2_ppl": {
        "value": wiki_ppl,
        "baseline": baselines["wikitext2_ppl"],
        "relative_degradation": wiki_ppl / baselines["wikitext2_ppl"] - 1.0,
        "passed": wiki_ppl <= baselines["wikitext2_ppl"] * 1.01,
    },
    "c4_ppl": {
        "value": c4_ppl,
        "baseline": baselines["c4_ppl"],
        "relative_degradation": c4_ppl / baselines["c4_ppl"] - 1.0,
        "passed": c4_ppl <= baselines["c4_ppl"] * 1.01,
    },
    "six_task_macro": {
        "value": macro,
        "baseline": baselines["six_task_macro"],
        "absolute_drop": baselines["six_task_macro"] - macro,
        "passed": macro >= baselines["six_task_macro"] - 0.005,
    },
    "effective_bits": {
        "value": effective_bits,
        "baseline": baselines["effective_bits"],
        "absolute_delta": abs(effective_bits - baselines["effective_bits"]),
        "passed": abs(effective_bits - baselines["effective_bits"]) <= 0.001,
    },
}
failed = [name for name, row in metrics.items() if not row["passed"]]
payload = {
    "schema_version": "fqss_tcap_quality_gate_v1",
    "baselines": baselines,
    "thresholds": thresholds,
    "identity_checks": identity_checks,
    "metrics": metrics,
    "passed": not failed,
    "failed_metrics": failed,
    "frozen_at_unix": time.time(),
}
(final / "quality_gate.json").write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps({"quality_gate_passed": payload["passed"], "failed_metrics": failed}, indent=2))
if failed:
    raise SystemExit(45)
PY
  rc="$?"
  if [[ "$rc" -eq 45 ]]; then
    write_aggregate "killed_quality" "quality_gate_failed" "$PREP_CIRS_SECONDS"
    exit 0
  fi
  exit "$rc"
}

write_aggregate "completed_quality" "fqss_recall_cost_cirs_and_quality_completed" "$PREP_CIRS_SECONDS"
