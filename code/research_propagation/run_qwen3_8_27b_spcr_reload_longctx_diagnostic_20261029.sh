#!/usr/bin/env bash
set -Eeuo pipefail

GPU=${1:?one physical GPU index required}
STAMP=${2:?timestamp required}
ANCHOR=${3:?clean AutoRound text checkpoint required}
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "GPU must be a physical index from 0 to 7" >&2; exit 2; }

PROJECT_ROOT=/data01/home/zukang.xu/workspace/ai_agent/paper_wrighting/papers/perblock
RUNTIME_ROOT="$PROJECT_ROOT/code/table_fill_runtime_20261021"
SOURCE=/data01/home/zukang.xu/.cache/models/Qwen3.8-27B
TEXT_SOURCE="$RUNTIME_ROOT/code/research_propagation/checkpoints/qwen3_8_27b_text_source_seed42_20261024-211158"
DIAGNOSTIC="$PROJECT_ROOT/code/research_propagation/diagnose_spcr_qwen35_reload_modulewise_20261013.py"
PYTHON=/data01/home/zukang.xu/anaconda3/envs/xh2/bin/python
OUT="$RUNTIME_ROOT/code/research_propagation/results/feishu_gaps_20261021/qwen3_8_27b_spcr_reload_longctx_diagnostic_$STAMP"

[[ -s "$SOURCE/config.json" && -s "$TEXT_SOURCE/language_scope_manifest.json" \
   && -s "$ANCHOR/config.json" && -s "$DIAGNOSTIC" ]] || {
  echo "missing Qwen3.8-27B source, text source, anchor, or diagnostic" >&2
  exit 2
}
if [[ -e "$OUT" ]]; then
  # The dispatcher may reach this diagnostic after a parallel lane has already
  # completed it. Reuse only a receipt for these exact inputs and checks.
  "$PYTHON" - "$OUT/preflight/preflight.json" "$OUT/COMPLETED.txt" \
    "$SOURCE" "$TEXT_SOURCE" "$ANCHOR" <<'PY'
import json
import sys
from pathlib import Path

result_path, completed_path = map(Path, sys.argv[1:3])
expected = {
    "full_source": str(Path(sys.argv[3]).resolve()),
    "text_source": str(Path(sys.argv[4]).resolve()),
    "anchor": str(Path(sys.argv[5]).resolve()),
    "expected_layers": 64,
    "expected_language_tensors": 851,
    "seqlen": 512,
}
try:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    config = payload.get("config", {})
    completed = completed_path.read_text(encoding="utf-8")
    if (
        payload.get("status") != "diagnostic_complete"
        or not isinstance(payload.get("production_gate_passed"), bool)
        or any(config.get(key) != value for key, value in expected.items())
        or "status=diagnostic_complete" not in completed
        or not payload.get("report")
        or not Path(payload["report"]).is_file()
    ):
        raise ValueError("existing diagnostic receipt does not match the frozen run")
except (OSError, json.JSONDecodeError, TypeError, ValueError) as error:
    print(f"refusing to reuse incomplete or mismatched output {result_path.parent}: {error}", file=sys.stderr)
    raise SystemExit(2)
print(f"reusing complete diagnostic receipt: {result_path}")
PY
  exit $?
fi
mkdir -p "$OUT"
on_error() {
  status=$?
  printf 'status=failed\nexit_code=%s\nfailed_at=%s\n' "$status" "$(date --iso-8601=seconds)" > "$OUT/FAILED.txt"
  exit "$status"
}
trap on_error ERR

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_ENABLE_PARALLEL_LOADING=false HF_PARALLEL_LOADING_WORKERS=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$RUNTIME_ROOT/runtime_site:$RUNTIME_ROOT/code:$PROJECT_ROOT/code${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" -u "$DIAGNOSTIC" \
  --full-source "$SOURCE" --text-source "$TEXT_SOURCE" --anchor "$ANCHOR" \
  --output-dir "$OUT/preflight" --expected-layers 64 --expected-language-tensors 851 \
  --seqlen 512 --linear-block 0 --full-block 3 --trust-remote-code \
  > "$OUT/diagnostic.log" 2>&1

"$PYTHON" - "$OUT/preflight/preflight.json" "$OUT/COMPLETED.txt" <<'PY'
import json
import sys
from pathlib import Path

result_path, marker_path = map(Path, sys.argv[1:])
result = json.loads(result_path.read_text(encoding="utf-8"))
if result.get("status") != "diagnostic_complete":
    raise SystemExit(f"reload diagnostic did not complete: {result.get('status')}")
marker_path.write_text(
    "status=diagnostic_complete\n"
    f"production_gate_passed={result.get('production_gate_passed')}\n",
    encoding="utf-8",
)
PY
