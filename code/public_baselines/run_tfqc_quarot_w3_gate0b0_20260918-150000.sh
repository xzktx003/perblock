#!/usr/bin/env bash
set -euo pipefail

ROOT="/data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock"
PYTHON="/tmp/perblock_lightcompress_env_86f564d/bin/python"
TRANSFORMED_MODEL="code/research_propagation/results/tfqc_qwen3_4b_gate0a1_retry2_20260918-142400/quarot_model/transformed_model"
ANCHOR_MODEL="code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
ANCHOR_AUDIT="code/public_baselines/results/qwen3_4b_autoround_w3_bit_audit_20260918-145341.json"
RUN_ROOT="code/research_propagation/results/tfqc_qwen3_4b_quarot_w3_autoround_gate0b0_20260918-150000"
MODEL_DIR="$RUN_ROOT/model"
RESULT_ROOT="code/public_baselines/results/tfqc_qwen3_4b_quarot_w3_gate0b0_20260918-150000"
MANIFEST="$RUN_ROOT/run_manifest.json"
LOG_FILE="$RUN_ROOT/gate0b0.log"

cd "$ROOT"
if [[ -e "$RUN_ROOT" || -e "$RESULT_ROOT" ]]; then
  printf 'Refusing to overwrite an existing Gate-0B0 result directory.\n' >&2
  exit 1
fi
mkdir -p "$RUN_ROOT" "$RESULT_ROOT" "$RESULT_ROOT/tmp"
exec >"$LOG_FILE" 2>&1

export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="code"
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$ROOT/$RESULT_ROOT/tmp"

assert_selected_gpu_idle() {
  local memory_used
  local compute_pids
  memory_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 | tr -d '[:space:]')"
  compute_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 | tr -d '[:space:]')"
  if [[ ! "$memory_used" =~ ^[0-9]+$ ]] || (( memory_used > 1024 )); then
    printf 'Refusing to use physical GPU1: memory_used_mib=%s\n' "$memory_used"
    return 1
  fi
  if [[ -n "$compute_pids" ]]; then
    printf 'Refusing to use physical GPU1: compute_pids=%s\n' "$compute_pids"
    return 1
  fi
}

finish_manifest() {
  local exit_code=$?
  trap - EXIT
  if [[ -f "$MANIFEST" ]]; then
    "$PYTHON" - "$MANIFEST" "$exit_code" <<'PY' || true
import json
import sys
import time
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
payload["end_time_unix"] = time.time()
payload["return_code"] = int(sys.argv[2])
payload["completed"] = int(sys.argv[2]) == 0
path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
  fi
  exit "$exit_code"
}
trap finish_manifest EXIT

assert_selected_gpu_idle
printf 'Gate-0B0 start: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
printf 'Pipeline: frozen BF16 QuaRot export -> AutoRound/MSE symmetric W3A16/G128\n'
printf 'Calibration: Pile-10k, 128 x 2048, 200 iterations, batch 8, fixed seed 42\n'
printf 'Physical GPU 1 only; single visible device maps to logical cuda:0\n'
printf 'Evaluation: AutoRound anchor and candidate, WikiText-2 validation, 8 x 2048, BF16\n'

"$PYTHON" - "$MANIFEST" "$TRANSFORMED_MODEL" <<'PY'
import hashlib
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

manifest_path = Path(sys.argv[1])
model_dir = Path(sys.argv[2])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


versions = {}
for package in ("torch", "transformers", "datasets", "accelerate", "safetensors"):
    try:
        versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        versions[package] = "missing"

auto_round_commit = subprocess.run(
    ["git", "-C", "code/auto_round", "rev-parse", "HEAD"],
    check=False,
    capture_output=True,
    text=True,
)
quantizer_path = Path("code/research_propagation/quantize_consumer_projected.py")
payload = {
    "objective": "Validate QuaRot-to-W3G128 initialization before TFQC control training",
    "source_model": str(model_dir.resolve()),
    "source_files": {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(model_dir.glob("*.safetensors"))
    },
    "quantizer_script": str(quantizer_path.resolve()),
    "quantizer_script_sha256": sha256(quantizer_path),
    "auto_round_commit": (
        auto_round_commit.stdout.strip() if auto_round_commit.returncode == 0 else "not-a-git-checkout"
    ),
    "quantization": {
        "method": "AutoRound/MSE",
        "weight_bits": 3,
        "activation_bits": 16,
        "group_size": 128,
        "symmetric": True,
        "dataset": "NeelNanda/pile-10k",
        "samples": 128,
        "sequence_length": 2048,
        "iterations": 200,
        "batch_size": 8,
        "seed": 42,
        "export_format": "auto_gptq",
        "trainable_scope": "standard AutoRound quantizer parameters only; TFQC is not trained in this gate",
    },
    "comparison": {
        "anchor_model": str(Path(
            "code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model"
        ).resolve()),
        "ppl_dataset": "wikitext-2-raw-v1:validation",
        "ppl_seqlen": 2048,
        "ppl_segments": 8,
        "physical_gpu": "1",
        "visible_gpu_count": 1,
    },
    "packages": versions,
    "started_at_unix": time.time(),
}
manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$ANCHOR_MODEL" \
  --output "$RESULT_ROOT/autoround_anchor_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

assert_selected_gpu_idle
/usr/bin/time -v "$PYTHON" code/research_propagation/quantize_consumer_projected.py \
  --model "$TRANSFORMED_MODEL" \
  --output-dir "$MODEL_DIR" \
  --mode mse \
  --dataset NeelNanda/pile-10k \
  --bits 3 \
  --group-size 128 \
  --seqlen 2048 \
  --nsamples 128 \
  --iters 200 \
  --batch-size 8 \
  --device-map 0 \
  --seed 42 \
  --force-llm-mode \
  --deterministic \
  --export-format auto_gptq \
  2>&1 | tee "$RUN_ROOT/quantize.log"

"$PYTHON" code/public_baselines/audit_effective_bitwidth.py \
  --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 \
  --method QuaRot-AutoRound-W3G128 \
  --output "$RESULT_ROOT/candidate_bitwidth.json" \
  --bits 3 \
  --group-size 128 \
  --scale-bits 16 \
  --zero-bits 0 \
  --residual-bits 16 \
  --packed-model "$MODEL_DIR"

assert_selected_gpu_idle
"$PYTHON" code/research_propagation/evaluate_ppl.py \
  --model "$MODEL_DIR" \
  --output "$RESULT_ROOT/quarot_candidate_wikitext2_validation.json" \
  --dataset wikitext2 \
  --split validation \
  --max-samples 8 \
  --seqlen 2048 \
  --dtype bfloat16 \
  --device cuda:0

"$PYTHON" code/research_propagation/evaluate_tfqc_w3_matched_gate0b0.py \
  --anchor-ppl "$RESULT_ROOT/autoround_anchor_wikitext2_validation.json" \
  --candidate-ppl "$RESULT_ROOT/quarot_candidate_wikitext2_validation.json" \
  --anchor-audit "$ANCHOR_AUDIT" \
  --candidate-audit "$RESULT_ROOT/candidate_bitwidth.json" \
  --anchor-model "$ANCHOR_MODEL" \
  --candidate-model "$MODEL_DIR" \
  --output "$RESULT_ROOT/tfqc_w3_matched_gate0b0_20260918-150000.json" \
  --physical-gpu 1 \
  --max-relative-ppl-increase-percent 1.0 \
  --max-bpw-gap 0.05

printf 'Gate-0B0 completed: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
