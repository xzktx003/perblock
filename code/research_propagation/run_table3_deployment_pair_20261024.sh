#!/usr/bin/env bash
set -euo pipefail

# Args: physical GPU, label, model-spec JSON, output directory, optional selection receipt, optional --resume.
GPU=${1:?physical GPU required}
LABEL=${2:?run label required}
MODEL_SPECS=${3:?model-spec JSON required}
OUT=${4:?output directory required}
SELECTION=${5:-}
RESUME=${6:-}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "invalid physical GPU: $GPU" >&2; exit 2; }
[[ -s "$MODEL_SPECS" ]] || { echo "missing model specs: $MODEL_SPECS" >&2; exit 2; }
[[ -z "$RESUME" || "$RESUME" == "--resume" ]] || { echo "sixth argument must be --resume" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
CODE_ROOT="$RUNTIME_ROOT/code"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 PERBLOCK_OS_CPU_COUNT_CAP=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$CODE_ROOT:$CODE_ROOT/research_propagation${PYTHONPATH:+:$PYTHONPATH}"
cd "$RUNTIME_ROOT"
if [[ "$RESUME" == "--resume" ]]; then
  [[ -s "$OUT/benchmark.json" ]] || { echo "cannot resume without benchmark.json: $OUT" >&2; exit 2; }
  printf 'gpu=%s\nlabel=%s\nmodel_specs=%s\nresumed_at=%s\n' "$GPU" "$LABEL" "$MODEL_SPECS" "$(date --iso-8601=seconds)" > "$OUT/resume_config_$(date +%Y%m%d-%H%M%S).txt"
else
  printf 'gpu=%s\nlabel=%s\nmodel_specs=%s\nstarted_at=%s\n' "$GPU" "$LABEL" "$MODEL_SPECS" "$(date --iso-8601=seconds)" > "$OUT/config.txt"
fi

BENCHMARK_ARGS=(
  --model-specs "$MODEL_SPECS" --output "$OUT/benchmark.json"
  --loader transformers --dtype bfloat16 --device cuda:0
  --batch-sizes 1,4 --context-lengths 512,2048 --output-tokens 128
  --warmup-iters 10 --measure-iters 30 --peer-wait-timeout-seconds 0
  --trust-remote-code
)
[[ "$RESUME" != "--resume" ]] || BENCHMARK_ARGS+=(--resume)
if [[ "$RESUME" == "--resume" ]]; then
  "$PYTHON" -u code/research_propagation/benchmark_spcr_deployment_20261012.py "${BENCHMARK_ARGS[@]}" \
    >> "$OUT/benchmark.stdout.json" 2>> "$OUT/benchmark.stderr.log"
else
  "$PYTHON" -u code/research_propagation/benchmark_spcr_deployment_20261012.py "${BENCHMARK_ARGS[@]}" \
    > "$OUT/benchmark.stdout.json" 2> "$OUT/benchmark.stderr.log"
fi

"$PYTHON" - "$OUT/benchmark.json" <<'PY'
import json, sys
from pathlib import Path
from publish_spcr_benchmark_20261012 import verify_benchmark
payload=json.loads(Path(sys.argv[1]).read_text())
if len(payload.get("models", [])) == 2:
    verify_benchmark(payload)
print(json.dumps({"status":payload.get("status"),"models":len(payload.get("models",[]))}))
PY

REPORT_ARGS=(--benchmark "$OUT/benchmark.json" --label "$LABEL")
[[ -z "$SELECTION" ]] || REPORT_ARGS+=(--selection "$SELECTION")
"$PYTHON" code/research_propagation/write_table3_deployment_report_20261024.py "${REPORT_ARGS[@]}" \
  --report-root "$PROJECT_ROOT/report" \
  > "$OUT/report_receipt.json"
printf 'status=complete\ncompleted_at=%s\nreport_receipt=%s\n' \
  "$(date --iso-8601=seconds)" "$OUT/report_receipt.json" > "$OUT/COMPLETED.txt"
