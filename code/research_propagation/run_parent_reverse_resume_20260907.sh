#!/usr/bin/env bash
set -euo pipefail
cd /data01/home/xuzk/workspace/ai_agent/paper_wrighting/papers/perblock
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=code
export TOKENIZERS_PARALLELISM=false
RESULT=code/research_propagation/results/parent_pair_autoround_anchor_20260907-153326
AUTO=code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/model
TESSERA=code/public_baselines/results/lightcompress_tesseraq_qwen3_4b_w3_native_pack_20260829/model
python code/research_propagation/compose_gptq_blocks.py --anchor "$AUTO" --candidate "$TESSERA" --selection "$RESULT/finite_resolution_selection.json" --output-dir "$RESULT/model" --manifest "$RESULT/composition.json" --output-packing-format auto_round > "$RESULT/composition_native.log" 2>&1
python code/research_propagation/evaluate_ppl.py --model "$RESULT/model" --output "$RESULT/packing_screen_replay.json" --seqlen 2048 --split validation --max-samples 8 --device cuda:0 --dtype bfloat16 > "$RESULT/packing_screen_replay.log" 2>&1
python - "$RESULT" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
selection = json.loads((root / 'interaction_risk_selection.json').read_text())
accepted = json.loads((root / 'finite_resolution_selection.json').read_text())['accepted_blocks']
expected = next(row['exact_screen_risk']['mean_nll'] for row in selection['exact_screen_results'] if row['blocks'] == accepted)
actual = json.loads((root / 'packing_screen_replay.json').read_text())['mean_nll']
if abs(actual - expected) > 1e-5:
    raise RuntimeError(f'Packed replay mismatch: {actual=} {expected=}')
print(f'Packed screen replay passed: {actual=} {expected=}')
PY
python code/research_propagation/evaluate_ppl.py --model "$RESULT/model" --output "$RESULT/wikitext2_ppl_full.json" --seqlen 2048 --split test --device cuda:0 --dtype bfloat16 > "$RESULT/ppl.log" 2>&1
python code/research_propagation/evaluate_six_tasks.py --model "$RESULT/model" --model-key qwen3_4b_parent_autoround_anchor --output "$RESULT/six_tasks_full.json" --device cuda:0 --dtype bfloat16 --batch-size 8 --samples-dir "$RESULT/samples" > "$RESULT/six_tasks.log" 2>&1
python code/public_baselines/audit_effective_bitwidth.py --reference-model /data01/datasets/Qwen3-4B-Instruct-2507 --method CIRS-parent-autoround_anchor --bits 3 --group-size 128 --scale-bits 16 --zero-bits 3 --residual-bits 16 --packed-model "$RESULT/model" --output "$RESULT/effective_bitwidth.json" > "$RESULT/effective_bitwidth.log" 2>&1
