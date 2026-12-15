"""Evaluate one of two inference-identical checkpoints and reuse exact outputs.

This is not an independent repeat.  The manifest explicitly records that the
right-side quality artifacts are hard links to the single evaluation because all
inference-critical checkpoint files are byte-identical.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inference_checkpoint_hashes(root):
    names = ['config.json', 'generation_config.json', 'quantization_config.json',
             'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
             'model.safetensors.index.json']
    names.extend(path.name for path in sorted(root.glob('model-*.safetensors')))
    missing = [name for name in names if not (root/name).is_file()]
    if missing or not any(name.endswith('.safetensors') for name in names):
        raise FileNotFoundError(f'incomplete inference checkpoint: {missing}')
    return {name: file_sha256(root/name) for name in names}


def hardlink_tree(source, target):
    target.mkdir()
    for path in source.iterdir():
        if path.is_dir():
            hardlink_tree(path, target/path.name)
        elif path.is_file():
            os.link(path, target/path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--left-model', type=Path, required=True)
    parser.add_argument('--right-model', type=Path, required=True)
    parser.add_argument('--left-selection', type=Path, required=True)
    parser.add_argument('--right-selection', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-key', required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible:
        raise ValueError('exactly one visible GPU required')
    left_hashes = inference_checkpoint_hashes(args.left_model)
    right_hashes = inference_checkpoint_hashes(args.right_model)
    if left_hashes != right_hashes:
        raise ValueError('checkpoints are not inference-identical; evaluate both')
    output = args.output_dir.resolve()
    left = output/'left'
    left.mkdir(parents=True)
    manifest = dict(
        left_model=str(args.left_model.resolve()), right_model=str(args.right_model.resolve()),
        inference_files_sha256=left_hashes,
        left_selection=str(args.left_selection.resolve()),
        right_selection=str(args.right_selection.resolve()),
        selection_sha256={
            'left': file_sha256(args.left_selection),
            'right': file_sha256(args.right_selection)},
        evaluation_reused_due_to_bitwise_checkpoint_identity=True,
        independent_evaluation_repeats=1,
        ppl=dict(dataset='wikitext-2-raw-v1:test', seqlen=2048),
        tasks=dict(arc_challenge='acc_norm', arc_easy='acc_norm',
                   hellaswag='acc_norm', lambada_openai='acc', piqa='acc',
                   winogrande='acc', batch_size=8),
        physical_gpu=visible, frozen_at_unix=time.time())
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'code')

    def run(command, log):
        begin = time.perf_counter()
        with log.open('x') as stream:
            subprocess.run(command, cwd=root, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        return time.perf_counter()-begin

    ppl = run([sys.executable, '-m', 'research_propagation.evaluate_ppl',
               '--model', str(args.left_model.resolve()),
               '--output', str(left/'wikitext2_ppl_full.json'), '--seqlen', '2048',
               '--split', 'test', '--dtype', 'bfloat16'], left/'ppl.log')
    tasks = run([sys.executable, '-m', 'research_propagation.evaluate_six_tasks',
                 '--model', str(args.left_model.resolve()), '--model-key', args.model_key,
                 '--output', str(left/'six_tasks_full.json'),
                 '--samples-dir', str(left/'samples'), '--batch-size', '8',
                 '--dtype', 'bfloat16'], left/'six_tasks.log')
    (left/'evaluation_cost.json').write_text(json.dumps(dict(
        ppl_seconds=ppl, six_tasks_seconds=tasks,
        evaluation_reused_for_right=True, completed_at_unix=time.time()), indent=2)+'\n')
    hardlink_tree(left, output/'right')
    paired = run([sys.executable, '-m', 'research_propagation.paired_quality_intervals',
                  '--left', str(left), '--right', str(output/'right'),
                  '--output', str(output/'left_vs_right_intervals.json')], output/'paired.log')
    summary = dict(
        ppl=json.loads((left/'wikitext2_ppl_full.json').read_text())['perplexity'],
        macro=json.loads((left/'six_tasks_full.json').read_text())['macro_average_accuracy'],
        intervals=json.loads((output/'left_vs_right_intervals.json').read_text()),
        paired_seconds=paired,
        interpretation='one evaluation reused because final inference checkpoints are byte-identical')
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({'ppl': summary['ppl'], 'macro': summary['macro'],
                      'macro_interval': summary['intervals']['macro'],
                      'ppl_interval': summary['intervals']['ppl']}, indent=2))


if __name__ == '__main__':
    main()
