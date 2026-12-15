"""Sequential final evaluation of previously frozen sparse-pilot selections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']:
        raise ValueError('one visible GPU required')
    root=Path(__file__).resolve().parents[2]
    args.output_dir=args.output_dir.resolve()
    selections={name:args.selection_dir/f'{name}_selection.json' for name in ('diagnostic','local_mse','uniform','full')}
    protocol=dict(selection_files={name:str(path.resolve()) for name,path in selections.items()},
                  selection_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in selections.items()},
                  frozen_at_unix=time.time(),physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                  ppl_seqlen=2048,six_task_batch_size=8,selection_changes_allowed=False)
    args.output_dir.mkdir(parents=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    env=os.environ.copy();env['PYTHONPATH']=str(root/'code')
    def run(command,log):
        begin=time.perf_counter()
        with log.open('x') as output:
            subprocess.run(command,cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT,check=True)
        return time.perf_counter()-begin
    for name,path in selections.items():
        selection=json.loads(path.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=protocol['selection_sha256'][name]:
            raise ValueError('frozen selection changed')
        lane=args.output_dir/name;lane.mkdir()
        model=lane/'model'
        compose=run([sys.executable,'-m','research_propagation.compose_gptq_blocks',
            '--anchor',selection['anchor'],'--candidate',selection['candidate'],'--selection',str(path.resolve()),
            '--output-dir',str(model),'--manifest',str(lane/'composition.json')],lane/'composition.log')
        ppl=run([sys.executable,'-m','research_propagation.evaluate_ppl','--model',str(model),
            '--output',str(lane/'wikitext2_ppl_full.json'),'--seqlen','2048','--split','test',
            '--dtype','bfloat16'],lane/'ppl.log')
        tasks=run([sys.executable,'-m','research_propagation.evaluate_six_tasks','--model',str(model),
            '--model-key',f'sparse_pilot_{name}','--output',str(lane/'six_tasks_full.json'),
            '--samples-dir',str(lane/'samples'),'--batch-size','8','--dtype','bfloat16'],lane/'six_tasks.log')
        (lane/'evaluation_cost.json').write_text(json.dumps(dict(final_composition_seconds=compose,
            ppl_seconds=ppl,six_tasks_seconds=tasks,completed_at_unix=time.time()),indent=2)+'\n')
    for name in ('diagnostic','local_mse','uniform'):
        run([sys.executable,'-m','research_propagation.paired_quality_intervals',
            '--left',str(args.output_dir/name),'--right',str(args.output_dir/'full'),
            '--output',str(args.output_dir/f'{name}_vs_full_intervals.json')],args.output_dir/f'{name}_paired.log')
    run([sys.executable,'-m','research_propagation.paired_quality_intervals',
         '--left',str(args.output_dir/'diagnostic'),'--right',str(args.output_dir/'uniform'),
         '--output',str(args.output_dir/'diagnostic_vs_uniform_intervals.json')],args.output_dir/'diagnostic_uniform_paired.log')
    summary={name:dict(ppl=json.loads((args.output_dir/name/'wikitext2_ppl_full.json').read_text())['perplexity'],
                      macro=json.loads((args.output_dir/name/'six_tasks_full.json').read_text())['macro_average_accuracy'])
             for name in selections}
    (args.output_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
