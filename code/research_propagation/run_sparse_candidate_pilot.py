"""Frozen four-lane pilot; runs GPU programs strictly sequentially.

Validation-only pilot, not the final noninferiority experiment. No lane reads
another lane's outcome to change its generation scope or budget.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--diagnostic', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('one visible GPU required')
    diagnostic = json.loads(args.diagnostic.read_text())
    depth = len(diagnostic['summary'])
    count = len(diagnostic['selected_blocks'])
    if depth != 36 or count != 12:
        raise ValueError('this frozen pilot expects Qwen3-4B 36 blocks and 12 selected')
    lanes = {'diagnostic': diagnostic['selected_blocks'],
             'local_mse': diagnostic['local_mse_control_blocks'],
             'uniform': [1+3*i for i in range(12)],
             'full': list(range(depth))}
    scripts = ['quantize_consumer_projected.py', 'sparse_candidate_config.py',
               'compose_gptq_blocks.py', 'evaluate_ppl.py', 'run_sparse_candidate_pilot.py']
    hashes = {name: hashlib.sha256((root/'code/research_propagation'/name).read_bytes()).hexdigest()
              for name in scripts}
    protocol = dict(purpose='validation-only generation pilot; not a quality-certified result',
                    diagnostic_sha256=hashlib.sha256(args.diagnostic.read_bytes()).hexdigest(),
                    source=diagnostic['source'], anchor=diagnostic['anchor'], lanes=lanes,
                    training=dict(samples=32,seqlen=2048,iterations=50,batch_size=4,
                                  calibration='NeelNanda/pile-10k', seed=42, low_gpu_mem_usage=False),
                    validation=dict(split='validation',seqlen=2048,samples=8),
                    physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],source_sha256=hashes,
                    diagnostic_seconds=diagnostic['elapsed_seconds'],frozen_at_unix=time.time())
    args.output_dir.mkdir(parents=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Every selection is written before any optimization or validation is run.
    for name, blocks in lanes.items():
        lane = args.output_dir/name
        lane.mkdir()
        selection = dict(accepted_blocks=blocks, anchor=str(Path(diagnostic['anchor']).resolve()),
                         candidate=str(lane/'candidate'), purpose='raw generated scope, not certified acceptance')
        (lane/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root/'code')
    def run(command, log):
        begin = time.perf_counter()
        with log.open('x') as stream:
            subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,check=True)
        return time.perf_counter()-begin
    common = [sys.executable, '-m', 'research_propagation.evaluate_ppl']
    run(common+['--model',diagnostic['anchor'],'--output',str(args.output_dir/'anchor_validation.json'),
                '--split','validation','--seqlen','2048','--max-samples','8','--dtype','bfloat16'],
        args.output_dir/'anchor_validation.log')
    for name, blocks in lanes.items():
        lane = args.output_dir/name
        candidate, combined = lane/'candidate', lane/'combined'
        generation = run([sys.executable,'-m','research_propagation.quantize_consumer_projected',
             '--model',diagnostic['source'],'--output-dir',str(candidate),'--candidate-blocks',','.join(map(str,blocks)),
             '--mode','loq','--bits','3','--group-size','128','--nsamples','32','--seqlen','2048',
             '--iters','50','--batch-size','4','--device-map','0','--force-llm-mode','--deterministic',
             '--enable-alg-ext','--qdq-displacement-budget','0.10','--qdq-metric','weight',
             '--qdq-samples-per-layer','4096','--qdq-grid-steps','16','--export-format','auto_gptq'],lane/'generation.log')
        composition = run([sys.executable,'-m','research_propagation.compose_gptq_blocks',
             '--anchor',diagnostic['anchor'],'--candidate',str(candidate),'--selection',str(lane/'selection.json'),
             '--output-dir',str(combined),'--manifest',str(lane/'composition.json')],lane/'composition.log')
        evaluation = run(common+['--model',str(combined),'--output',str(lane/'validation.json'),
             '--split','validation','--seqlen','2048','--max-samples','8','--dtype','bfloat16'],lane/'validation.log')
        cost = dict(generation_seconds=generation,composition_seconds=composition,
                    validation_seconds=evaluation,diagnostic_cost_separate=True,
                    completed_at_unix=time.time())
        (lane/'cost.json').write_text(json.dumps(cost,indent=2)+'\n')
    summary = {name: dict(cost=json.loads((args.output_dir/name/'cost.json').read_text()),
                          validation=json.loads((args.output_dir/name/'validation.json').read_text())) for name in lanes}
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({name:dict(nll=row['validation']['mean_nll'],cost=row['cost']) for name,row in summary.items()},indent=2))


if __name__=='__main__':
    main()
