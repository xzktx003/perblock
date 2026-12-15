"""Prospective one-lane pilot for repair-upper-bound candidate screening.

The candidate block set and all source hashes are persisted before AutoRound is
started.  The script uses one visible GPU and runs generation, composition, and
validation sequentially.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from research_propagation.pre_generation_diagnostic import mean_repair_upper_bounds


def select_upper_bound_blocks(diagnostic, count):
    scores = mean_repair_upper_bounds(diagnostic['records'])
    if count <= 0 or count > len(scores):
        raise ValueError('selected count must be within decoder depth')
    blocks = sorted(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:count])
    return blocks, [dict(block=i, repair_upper_bound=value) for i, value in enumerate(scores)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--selected-count', type=int, default=12)
    parser.add_argument('--explicit-blocks', help='comma-separated pre-frozen simple-control scope')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(output)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('exactly one visible GPU required')
    diagnostic = json.loads(args.diagnostic.read_text())
    ranked_blocks, scores = select_upper_bound_blocks(diagnostic, args.selected_count)
    if args.explicit_blocks is None:
        blocks = ranked_blocks
        selection_rule = 'repair_upper_bound_top_k'
    else:
        blocks = sorted(int(item.strip()) for item in args.explicit_blocks.split(','))
        if len(blocks) != args.selected_count or len(set(blocks)) != len(blocks):
            raise ValueError('explicit block count must equal selected-count without duplicates')
        if not blocks or blocks[0] < 0 or blocks[-1] >= len(scores):
            raise ValueError('explicit block outside decoder depth')
        selection_rule = 'explicit_pre_frozen_simple_control'
    lane = output / 'repair_bound'
    scripts = ['pre_generation_diagnostic.py', 'run_repair_bound_pilot.py',
               'quantize_consumer_projected.py', 'sparse_candidate_config.py',
               'compose_gptq_blocks.py', 'evaluate_ppl.py']
    hashes = {name: hashlib.sha256((root/'code/research_propagation'/name).read_bytes()).hexdigest()
              for name in scripts}
    protocol = dict(
        purpose='prospective repair-upper-bound sparse candidate generation pilot',
        method=(
            'rank blocks by mean ||FP_block(h_q)-Q_block(h_q)||_F * '
            '||dL_anchor/dh||_F; train only the frozen top-K; the score is a '
            'first-order absolute-effect upper bound, not an achieved-benefit claim'
        ),
        diagnostic=str(args.diagnostic.resolve()),
        diagnostic_sha256=hashlib.sha256(args.diagnostic.read_bytes()).hexdigest(),
        diagnostic_seconds=diagnostic['elapsed_seconds'],
        source=diagnostic['source'], anchor=diagnostic['anchor'],
        selection_rule=selection_rule,
        lanes={'repair_bound': blocks}, repair_upper_bound_scores=scores,
        training=dict(samples=32, seqlen=2048, iterations=50, batch_size=4,
                      calibration='NeelNanda/pile-10k', seed=42,
                      bits=3, group_size=128, low_gpu_mem_usage=False,
                      mode='loq', qdq_displacement_budget=.10),
        validation=dict(split='validation', seqlen=2048, samples=8),
        physical_gpu=visible, source_sha256=hashes, frozen_at_unix=time.time())
    lane.mkdir(parents=True)
    (output/'manifest.json').write_text(json.dumps(protocol, indent=2)+'\n')
    selection = dict(accepted_blocks=blocks,
                     anchor=str(Path(diagnostic['anchor']).resolve()),
                     candidate=str(lane/'candidate'),
                     purpose='raw generated scope, not risk-gate acceptance')
    (lane/'selection.json').write_text(json.dumps(selection, indent=2)+'\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'code')

    def run(command, log):
        begin = time.perf_counter()
        with log.open('x') as stream:
            subprocess.run(command, cwd=root, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        return time.perf_counter() - begin

    candidate, combined = lane/'candidate', lane/'combined'
    generation = run([
        sys.executable, '-m', 'research_propagation.quantize_consumer_projected',
        '--model', diagnostic['source'], '--output-dir', str(candidate),
        '--candidate-blocks', ','.join(map(str, blocks)), '--mode', 'loq',
        '--bits', '3', '--group-size', '128', '--nsamples', '32',
        '--seqlen', '2048', '--iters', '50', '--batch-size', '4',
        '--device-map', '0', '--force-llm-mode', '--deterministic',
        '--enable-alg-ext', '--qdq-displacement-budget', '0.10',
        '--qdq-metric', 'weight', '--qdq-samples-per-layer', '4096',
        '--qdq-grid-steps', '16', '--export-format', 'auto_gptq'],
        lane/'generation.log')
    composition = run([
        sys.executable, '-m', 'research_propagation.compose_gptq_blocks',
        '--anchor', diagnostic['anchor'], '--candidate', str(candidate),
        '--selection', str(lane/'selection.json'), '--output-dir', str(combined),
        '--manifest', str(lane/'composition.json')], lane/'composition.log')
    validation = run([
        sys.executable, '-m', 'research_propagation.evaluate_ppl',
        '--model', str(combined), '--output', str(lane/'validation.json'),
        '--split', 'validation', '--seqlen', '2048', '--max-samples', '8',
        '--dtype', 'bfloat16'], lane/'validation.log')
    cost = dict(generation_seconds=generation,
                composition_seconds=composition,
                validation_seconds=validation,
                diagnostic_cost_separate=True,
                completed_at_unix=time.time())
    (lane/'cost.json').write_text(json.dumps(cost, indent=2)+'\n')
    result = dict(blocks=blocks, cost=cost,
                  validation=json.loads((lane/'validation.json').read_text()))
    (output/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(blocks=blocks, mean_nll=result['validation']['mean_nll'],
                          cost=cost), indent=2))


if __name__ == '__main__':
    main()
