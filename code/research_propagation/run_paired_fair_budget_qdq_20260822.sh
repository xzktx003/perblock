#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 ]]; then
  echo "usage: $0 MODEL_PATH MODEL_TAG GPU_ID SEED BITS {standard|best} [RUN_ID]" >&2
  exit 2
fi

MODEL_PATH=$1
MODEL_TAG=$2
GPU_ID=$3
SEED=$4
BITS=$5
RECIPE=$6
RUN_ID=${7:-$(date +%Y%m%d-%H%M%S)}

case "$RECIPE" in
  standard)
    # Established W4 research protocol used by this repository's prior studies.
    # The AutoRound CLI documentation's generic preset uses seqlen=2048; this
    # 512-token protocol is intentionally for direct continuity with the local
    # W4 reports, which use 128x512x200.
    NSAMPLES=128
    SEQLEN=512
    ITERS=200
    BATCH_SIZE=8
    BASELINE_ALG_EXT=0
    ;;
  best)
    # AutoRound-Best budget recommended by the repository documentation for W2.
    NSAMPLES=512
    SEQLEN=2048
    ITERS=1000
    BATCH_SIZE=8
    BASELINE_ALG_EXT=1
    ;;
  *)
    echo "unsupported recipe: $RECIPE (expected standard or best)" >&2
    exit 2
    ;;
esac

if [[ "$BITS" == "2" && "$RECIPE" != "best" ]]; then
  echo "refusing an unfair W2 run: use the repository-recommended best recipe" >&2
  exit 2
fi
if [[ "$BITS" == "4" && "$RECIPE" != "standard" ]]; then
  echo "refusing a non-canonical W4 run: use the repository-recommended standard recipe" >&2
  exit 2
fi

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
RESULT_ROOT="$SCRIPT_DIR/results/${MODEL_TAG}_w${BITS}_s${SEED}_${RECIPE}_${RUN_ID}"
CANDIDATE_DIR="$RESULT_ROOT/loq_qdq_weight_d010"
BASELINE_DIR="$RESULT_ROOT/autoround_mse_${RECIPE}"
mkdir -p "$RESULT_ROOT"

COMMON_ARGS=(
  --model "$MODEL_PATH"
  --dataset NeelNanda/pile-10k
  --bits "$BITS"
  --group-size 128
  --seqlen "$SEQLEN"
  --nsamples "$NSAMPLES"
  --iters "$ITERS"
  --batch-size "$BATCH_SIZE"
  --device-map 0
  --seed "$SEED"
  --force-llm-mode
  --deterministic
)
BASELINE_EXTRA_ARGS=()
if [[ "$BASELINE_ALG_EXT" == "1" ]]; then
  BASELINE_EXTRA_ARGS+=(--enable-alg-ext)
fi
CANDIDATE_EXTRA_ARGS=()
# alg_ext is the repository's recommended rescue path for INT2, but its own
# implementation warns that W4 coverage is limited.  Keep the candidate on
# the same W4 recipe manifold as the established local baseline; otherwise a
# low-bit-specific extension can mask the effect of the QDQ trust geometry.
if (( BITS <= 3 )); then
  CANDIDATE_EXTRA_ARGS+=(--enable-alg-ext)
fi

cat >"$RESULT_ROOT/run_protocol.json" <<EOF
{
  "model": "$MODEL_PATH",
  "model_tag": "$MODEL_TAG",
  "gpu_id": $GPU_ID,
  "seed": $SEED,
  "bits": $BITS,
  "group_size": 128,
  "recipe": "$RECIPE",
  "dataset": "NeelNanda/pile-10k",
  "nsamples": $NSAMPLES,
  "seqlen": $SEQLEN,
  "iters": $ITERS,
  "batch_size": $BATCH_SIZE,
  "selection_dataset": "wikitext-2-raw-v1:validation",
  "report_dataset": "wikitext-2-raw-v1:test",
  "ppl_seqlen": 2048
}
EOF

export PYTHONPATH="$REPO_ROOT/code"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

python "$SCRIPT_DIR/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$BASELINE_DIR" \
  --mode mse \
  "${BASELINE_EXTRA_ARGS[@]}" \
  2>&1 | tee "$RESULT_ROOT/autoround_mse_${RECIPE}.log"

python "$SCRIPT_DIR/quantize_consumer_projected.py" \
  "${COMMON_ARGS[@]}" \
  --output-dir "$CANDIDATE_DIR" \
  --mode loq \
  "${CANDIDATE_EXTRA_ARGS[@]}" \
  --qdq-displacement-budget 0.10 \
  --qdq-metric weight \
  --qdq-samples-per-layer 4096 \
  --qdq-grid-steps 16 \
  2>&1 | tee "$RESULT_ROOT/loq_qdq_weight_d010.log"

for MODEL_DIR in "$BASELINE_DIR" "$CANDIDATE_DIR"; do
  python "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$MODEL_DIR" \
    --output "$MODEL_DIR/ppl_wikitext2_validation_2048.json" \
    --split validation \
    --seqlen 2048 \
    --device cuda:0 \
    --dtype bfloat16
  python "$SCRIPT_DIR/evaluate_ppl.py" \
    --model "$MODEL_DIR" \
    --output "$MODEL_DIR/ppl_wikitext2_2048.json" \
    --seqlen 2048 \
    --device cuda:0 \
    --dtype bfloat16
done

python - "$RESULT_ROOT" "$BASELINE_DIR" "$CANDIDATE_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
baseline_dir = Path(sys.argv[2])
candidate_dir = Path(sys.argv[3])

def read_ppl(path: Path) -> float:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return float(payload.get("perplexity", payload.get("ppl")))

baseline_validation = read_ppl(baseline_dir / "ppl_wikitext2_validation_2048.json")
candidate_validation = read_ppl(candidate_dir / "ppl_wikitext2_validation_2048.json")
baseline_test = read_ppl(baseline_dir / "ppl_wikitext2_2048.json")
candidate_test = read_ppl(candidate_dir / "ppl_wikitext2_2048.json")
accepted = candidate_validation <= baseline_validation
summary = {
    "baseline_validation_ppl": baseline_validation,
    "candidate_validation_ppl": candidate_validation,
    "validation_absolute_delta_candidate_minus_baseline": candidate_validation - baseline_validation,
    "validation_relative_delta_percent": (candidate_validation / baseline_validation - 1.0) * 100.0,
    "baseline_test_ppl": baseline_test,
    "candidate_test_ppl": candidate_test,
    "test_absolute_delta_candidate_minus_baseline": candidate_test - baseline_test,
    "test_relative_delta_percent": (candidate_test / baseline_test - 1.0) * 100.0,
    "ppl_gate_passed": accepted,
    "selection_decision": "accept_candidate" if accepted else "reject_candidate",
    "selected_model_dir": str(candidate_dir if accepted else baseline_dir),
    "selection_metric": "wikitext-2-raw-v1:validation_ppl_seqlen2048",
    "report_metric": "wikitext-2-raw-v1:test_ppl_seqlen2048",
}
(root / "ppl_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "paired fair-budget results: $RESULT_ROOT"
