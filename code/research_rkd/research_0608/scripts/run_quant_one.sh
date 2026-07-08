#!/usr/bin/env bash
# Quantize one Band-RKL tuned variant.
set -euo pipefail

NAME="${1:?variant name e.g. a035_t065}"
GPU="${2:-0}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE_ROOT="$(cd "$ROOT/../.." && pwd)"
PY=/data01/home/chenzx/anaconda3/envs/calib_bench/bin/python
QUANT="$WORKSPACE_ROOT/research_rkd/research_0605/scripts/quantize_proper_rkl.py"
CONFIG="$ROOT/EXPERIMENT_CONFIG.json"

read -r ALPHA TAU <<< "$("$PY" -c "
import json
cfg=json.load(open('$CONFIG'))
for c in cfg['candidates']:
    if c['name']=='$NAME':
        print(c['lr_alpha'], c['temperature'])
        break
")"

OUT="$ROOT/results/qwen3_8b/bit4/models/band_rkl_${NAME}"
LOG="$ROOT/logs/qwen3_8b_band_rkl_${NAME}_quant.log"
ITERS=200
LR=$(python3 -c "print($ALPHA/$ITERS)")

mkdir -p "$ROOT/logs" "$(dirname "$OUT")"
export CUDA_VISIBLE_DEVICES="$GPU"

if [[ -f "$OUT/config.json" ]]; then
  echo "[skip] $NAME already quantized"
  exit 0
fi

echo "[quant] $NAME lr_alpha=$ALPHA tau=$TAU lr=$LR"
"$PY" "$QUANT" \
  --model /data01/datasets/Qwen3-8B \
  --output-dir "$OUT" \
  --objective band_rkl \
  --lr "$LR" \
  --temperature "$TAU" \
  --bits 4 --group-size 128 --seqlen 512 --nsamples 128 --iters "$ITERS" \
  --batch-size 8 --device-map 0 --topk 64 --num-positions 32 \
  --trust-remote-code --force-llm-mode \
  2>&1 | tee "$LOG"

# Tag exp_config with 0608 metadata
"$PY" -c "
import json
from pathlib import Path
p=Path('$OUT/exp_config.json')
meta=json.loads(p.read_text())
meta['experiment']='research_0608'
meta['variant']='$NAME'
meta['lr_alpha']=$ALPHA
p.write_text(json.dumps(meta,indent=2)+'\n')
"
