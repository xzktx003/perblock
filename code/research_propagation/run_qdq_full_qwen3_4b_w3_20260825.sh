#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 PHYSICAL_GPU_ID" >&2
  exit 2
fi

GPU_ID=$1
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
MODEL=/data01/datasets/Qwen3-4B-Instruct-2507
RESULT_ROOT="$SCRIPT_DIR/results/qwen3_4b_w3_qdq_full_128x2048_i200_20260825"
MODEL_DIR="$RESULT_ROOT/model"
PPL_JSON="$RESULT_ROOT/wikitext2_ppl_full.json"
TASK_JSON="$RESULT_ROOT/six_tasks_full.json"

if [[ -e "$RESULT_ROOT" ]]; then
  echo "refusing to overwrite existing result directory: $RESULT_ROOT" >&2
  exit 1
fi

mkdir -p "$RESULT_ROOT"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTHONPATH="$REPO_ROOT/code"
export TOKENIZERS_PARALLELISM=false

python - "$RESULT_ROOT/run_protocol.json" "$MODEL" "$GPU_ID" "$REPO_ROOT" <<'PY'
import json
import subprocess
import sys
import time
from pathlib import Path

output, model, gpu, repo_root = sys.argv[1:]
payload = {
    "purpose": "full_budget_qdq_trust_vs_full_budget_autoround",
    "model": model,
    "format": "symmetric_integer_W3A16_group128",
    "method": {
        "objective": "middle_huber_terminal_band_rkl_fkl",
        "initializer": "activation_imatrix_scale_search",
        "deployment_constraint": "anchor_error_normalized_post_qdq_displacement",
        "qdq_budget": 0.10,
        "qdq_samples_per_layer": 4096,
        "qdq_grid_steps": 16,
        "trainable_scope": "rounding_clipping_scale_only",
    },
    "calibration": {
        "dataset": "NeelNanda/pile-10k",
        "samples": 128,
        "sequence_length": 2048,
        "iterations": 200,
        "batch_size": 8,
        "seed": 42,
    },
    "evaluation": {
        "ppl_dataset": "wikitext-2-raw-v1:test",
        "ppl_sequence_length": 2048,
        "tasks": [
            "arc_challenge",
            "arc_easy",
            "hellaswag",
            "lambada_openai",
            "piqa",
            "winogrande",
        ],
        "task_batch_size": 8,
    },
    "physical_gpu": gpu,
    "visible_gpu_count": 1,
    "auto_round_commit": subprocess.check_output(
        ["git", "-C", str(Path(repo_root) / "code" / "auto_round"), "rev-parse", "HEAD"],
        text=True,
    ).strip(),
    "started_at_unix": time.time(),
}
Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu \
  --format=csv,noheader >"$RESULT_ROOT/gpu_before.csv"

{
  /usr/bin/time -v python "$SCRIPT_DIR/quantize_consumer_projected.py" \
    --model "$MODEL" \
    --output-dir "$MODEL_DIR" \
    --mode loq \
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
    --enable-alg-ext \
    --qdq-displacement-budget 0.10 \
    --qdq-metric weight \
    --qdq-samples-per-layer 4096 \
    --qdq-grid-steps 16
} 2>&1 | tee "$RESULT_ROOT/quantize.log"

python "$SCRIPT_DIR/evaluate_ppl.py" \
  --model "$MODEL_DIR" \
  --output "$PPL_JSON" \
  --seqlen 2048 \
  --split test \
  --device cuda:0 \
  --dtype bfloat16 \
  2>&1 | tee "$RESULT_ROOT/ppl.log"

python "$SCRIPT_DIR/evaluate_six_tasks.py" \
  --model "$MODEL_DIR" \
  --model-key qwen3_4b_w3_qdq_full \
  --output "$TASK_JSON" \
  --device cuda:0 \
  --dtype bfloat16 \
  --batch-size 8 \
  2>&1 | tee "$RESULT_ROOT/six_tasks.log"

python - "$RESULT_ROOT/run_protocol.json" "$MODEL_DIR" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path

protocol_path, model_dir = map(Path, sys.argv[1:])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


payload = json.loads(protocol_path.read_text(encoding="utf-8"))
payload["completed_at_unix"] = time.time()
payload["completed"] = True
payload["model_files"] = {
    path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
    for path in sorted(model_dir.iterdir())
    if path.is_file() and path.stat().st_size < 5_000_000_000
}
protocol_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY

echo "completed: $RESULT_ROOT"
