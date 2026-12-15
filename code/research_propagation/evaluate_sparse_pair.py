"""Sequentially evaluate two frozen sparse selections and pair their samples."""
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
    parser.add_argument('--left-selection', type=Path, required=True)
    parser.add_argument('--right-selection', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--left-key', required=True)
    parser.add_argument('--right-key', required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('exactly one visible GPU required')
    root = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    selections = {'left': args.left_selection, 'right': args.right_selection}
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
              for name, path in selections.items()}
    manifest = dict(
        selections={name: str(path.resolve()) for name, path in selections.items()},
        selection_sha256=hashes, keys={'left': args.left_key, 'right': args.right_key},
        ppl=dict(dataset='wikitext-2-raw-v1:test', seqlen=2048),
        tasks=dict(arc_challenge='acc_norm', arc_easy='acc_norm',
                   hellaswag='acc_norm', lambada_openai='acc', piqa='acc',
                   winogrande='acc', batch_size=8),
        quality_test_opened_after_both_selections=True,
        physical_gpu=visible, frozen_at_unix=time.time())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'code')

    def run(command, log):
        begin = time.perf_counter()
        with log.open('x') as stream:
            subprocess.run(command, cwd=root, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        return time.perf_counter()-begin

    for name, path in selections.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f'{name} selection changed after freeze')
        selection = json.loads(path.read_text())
        lane = output/name
        lane.mkdir()
        model = lane/'model'
        compose = run([
            sys.executable, '-m', 'research_propagation.compose_gptq_blocks',
            '--anchor', selection['anchor'], '--candidate', selection['candidate'],
            '--selection', str(path.resolve()), '--output-dir', str(model),
            '--manifest', str(lane/'composition.json')], lane/'composition.log')
        ppl = run([
            sys.executable, '-m', 'research_propagation.evaluate_ppl',
            '--model', str(model), '--output', str(lane/'wikitext2_ppl_full.json'),
            '--seqlen', '2048', '--split', 'test', '--dtype', 'bfloat16'],
            lane/'ppl.log')
        task_key = args.left_key if name == 'left' else args.right_key
        tasks = run([
            sys.executable, '-m', 'research_propagation.evaluate_six_tasks',
            '--model', str(model), '--model-key', task_key,
            '--output', str(lane/'six_tasks_full.json'),
            '--samples-dir', str(lane/'samples'), '--batch-size', '8',
            '--dtype', 'bfloat16'], lane/'six_tasks.log')
        (lane/'evaluation_cost.json').write_text(json.dumps(dict(
            final_composition_seconds=compose, ppl_seconds=ppl,
            six_tasks_seconds=tasks, completed_at_unix=time.time()), indent=2)+'\n')
    paired = run([
        sys.executable, '-m', 'research_propagation.paired_quality_intervals',
        '--left', str(output/'left'), '--right', str(output/'right'),
        '--output', str(output/'left_vs_right_intervals.json')], output/'paired.log')
    summary = {}
    for name in selections:
        lane = output/name
        summary[name] = dict(
            ppl=json.loads((lane/'wikitext2_ppl_full.json').read_text())['perplexity'],
            macro=json.loads((lane/'six_tasks_full.json').read_text())['macro_average_accuracy'])
    summary['intervals'] = json.loads((output/'left_vs_right_intervals.json').read_text())
    summary['paired_seconds'] = paired
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'left': summary['left'], 'right': summary['right'],
                      'macro_interval': summary['intervals']['macro'],
                      'ppl_interval': summary['intervals']['ppl']}, indent=2))


if __name__ == '__main__':
    main()
