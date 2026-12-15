"""Evaluate one frozen sparse lane and pair it with an existing full baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--full-baseline', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-key', required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('exactly one visible GPU required')
    required = ['wikitext2_ppl_full.json', 'six_tasks_full.json', 'samples']
    if any(not (args.full_baseline/name).exists() for name in required):
        raise FileNotFoundError('full baseline lacks paired quality artifacts')
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    lane = output/'lane'
    lane.mkdir(parents=True)
    selection_hash = hashlib.sha256(args.selection.read_bytes()).hexdigest()
    scripts = ['evaluate_sparse_lane.py', 'compose_gptq_blocks.py',
               'evaluate_ppl.py', 'evaluate_six_tasks.py',
               'paired_quality_intervals.py']
    manifest = dict(
        selection=str(args.selection.resolve()), selection_sha256=selection_hash,
        full_baseline=str(args.full_baseline.resolve()),
        full_baseline_ppl_sha256=hashlib.sha256(
            (args.full_baseline/'wikitext2_ppl_full.json').read_bytes()).hexdigest(),
        full_baseline_tasks_sha256=hashlib.sha256(
            (args.full_baseline/'six_tasks_full.json').read_bytes()).hexdigest(),
        scripts_sha256={name: hashlib.sha256(
            (root/'code/research_propagation'/name).read_bytes()).hexdigest()
            for name in scripts},
        ppl=dict(dataset='wikitext-2-raw-v1:test', seqlen=2048),
        tasks=dict(arc_challenge='acc_norm', arc_easy='acc_norm',
                   hellaswag='acc_norm', lambada_openai='acc', piqa='acc',
                   winogrande='acc', batch_size=8),
        physical_gpu=visible, quality_test_opened_after_selection=True,
        frozen_at_unix=time.time())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'code')

    def run(command, log):
        begin = time.perf_counter()
        with log.open('x') as stream:
            subprocess.run(command, cwd=root, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        return time.perf_counter()-begin

    if hashlib.sha256(args.selection.read_bytes()).hexdigest() != selection_hash:
        raise ValueError('selection changed after manifest freeze')
    selection = json.loads(args.selection.read_text())
    model = lane/'model'
    compose = run([
        sys.executable, '-m', 'research_propagation.compose_gptq_blocks',
        '--anchor', selection['anchor'], '--candidate', selection['candidate'],
        '--selection', str(args.selection.resolve()), '--output-dir', str(model),
        '--manifest', str(lane/'composition.json')], lane/'composition.log')
    ppl = run([
        sys.executable, '-m', 'research_propagation.evaluate_ppl',
        '--model', str(model), '--output', str(lane/'wikitext2_ppl_full.json'),
        '--seqlen', '2048', '--split', 'test', '--dtype', 'bfloat16'],
        lane/'ppl.log')
    tasks = run([
        sys.executable, '-m', 'research_propagation.evaluate_six_tasks',
        '--model', str(model), '--model-key', args.model_key,
        '--output', str(lane/'six_tasks_full.json'), '--samples-dir', str(lane/'samples'),
        '--batch-size', '8', '--dtype', 'bfloat16'], lane/'six_tasks.log')
    paired = run([
        sys.executable, '-m', 'research_propagation.paired_quality_intervals',
        '--left', str(lane), '--right', str(args.full_baseline.resolve()),
        '--output', str(output/'vs_full_intervals.json')], output/'paired.log')
    cost = dict(final_composition_seconds=compose, ppl_seconds=ppl,
                six_tasks_seconds=tasks, paired_seconds=paired,
                completed_at_unix=time.time())
    (lane/'evaluation_cost.json').write_text(json.dumps(cost, indent=2)+'\n')
    summary = dict(
        ppl=json.loads((lane/'wikitext2_ppl_full.json').read_text())['perplexity'],
        macro=json.loads((lane/'six_tasks_full.json').read_text())['macro_average_accuracy'],
        intervals=json.loads((output/'vs_full_intervals.json').read_text()), cost=cost)
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'ppl': summary['ppl'], 'macro': summary['macro'],
                      'macro_interval': summary['intervals']['macro'],
                      'ppl_interval': summary['intervals']['ppl']}, indent=2))


if __name__ == '__main__':
    main()
