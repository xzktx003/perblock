"""Paired document/segment bootstrap for frozen model comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np

METRICS = {'arc_challenge':'acc_norm','arc_easy':'acc_norm','hellaswag':'acc_norm',
           'lambada_openai':'acc','piqa':'acc','winogrande':'acc'}


def paired_differences(left, right, metric):
    def indexed(rows):
        out = {}
        for r in rows:
            key = r['doc_id']
            if key in out:
                raise ValueError('duplicate document id')
            out[key] = r
        return out
    a,b = indexed(left),indexed(right)
    if not a or set(a)!=set(b):
        raise ValueError('unmatched documents')
    differences = []
    for key in sorted(a):
        for field in ('doc_hash','prompt_hash','target_hash'):
            if not a[key].get(field) or a[key][field]!=b[key].get(field):
                raise ValueError(f'unmatched {field}')
        if a[key][metric] not in (0,1) or b[key][metric] not in (0,1):
            raise ValueError('expected binary per-document accuracy')
        differences.append(float(a[key][metric])-float(b[key][metric]))
    return np.asarray(differences)


def bootstrap_binary_difference(differences, rng, repeats):
    # Exact empirical resampling distribution for ternary paired differences.
    counts=np.array([(differences==value).sum() for value in (-1,0,1)])
    draws=rng.multinomial(len(differences),counts/len(differences),size=repeats)
    return (draws[:,2]-draws[:,0])/len(differences)


def interval(samples):
    return np.quantile(samples,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--left',type=Path,required=True)
    p.add_argument('--right',type=Path,required=True)
    p.add_argument('--left-samples',type=Path)
    p.add_argument('--right-samples',type=Path)
    p.add_argument('--left-ppl',type=Path)
    p.add_argument('--right-ppl',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeats',type=int,default=10000)
    args=p.parse_args()
    left_samples=args.left_samples or args.left/'samples'
    right_samples=args.right_samples or args.right/'samples'
    left_ppl=args.left_ppl or args.left/'wikitext2_ppl_full.json'
    right_ppl=args.right_ppl or args.right/'wikitext2_ppl_full.json'
    if args.repeats<100:
        raise ValueError('at least 100 bootstrap replicates required')
    rng=np.random.default_rng(20260907) # Monte Carlo reproducibility, not model seed ablation.
    result={'left':str(args.left.resolve()),'right':str(args.right.resolve()),'repeats':args.repeats,
            'left_samples':str(left_samples.resolve()),'right_samples':str(right_samples.resolve()),
            'left_ppl':str(left_ppl.resolve()),'right_ppl':str(right_ppl.resolve()),
            'interpretation':'exploratory paired empirical bootstrap; documents within tasks and contiguous 2048-token segments treated as resampling units; no training-seed ablation; no multiple-comparison adjustment', 'tasks':{}}
    draws=[];points=[]
    for task,metric in METRICS.items():
        read=lambda root:[json.loads(x) for x in (root/f'{task}.jsonl').read_text().splitlines()]
        diff=paired_differences(read(left_samples),read(right_samples),metric)
        sample=bootstrap_binary_difference(diff,rng,args.repeats)
        draws.append(sample);points.append(float(diff.mean()))
        result['tasks'][task]={'n':len(diff),'difference_pp':100*float(diff.mean()),'ci95_pp':interval(100*sample),
                               'left_only_correct':int((diff==1).sum()),'right_only_correct':int((diff==-1).sum())}
    result['macro']={'difference_pp':100*float(np.mean(points)), 'ci95_pp':interval(100*np.mean(draws,axis=0))}
    a=json.loads(left_ppl.read_text())
    b=json.loads(right_ppl.read_text())
    if a['dataset']!=b['dataset'] or a['seqlen']!=2048 or b['seqlen']!=2048:
        raise ValueError('PPL dataset/length mismatch')
    x=a['segment_results'];y=b['segment_results']
    if not x or len(x)!=len(y):
        raise ValueError('PPL segments missing or unmatched')
    for l,r in zip(x,y):
        if any(l[k]!=r[k] for k in ('segment','tokens','input_sha256')):
            raise ValueError('PPL segment identities differ')
    diffs=np.array([(l['nll_sum']-r['nll_sum'])/l['tokens'] for l,r in zip(x,y)])
    if len({s['tokens'] for s in x})!=1:
        raise ValueError('equal-length PPL segments required')
    samples=diffs[rng.integers(0,len(diffs),size=(args.repeats,len(diffs)))].mean(axis=1)
    result['ppl']={'left_minus_right_nll':float(diffs.mean()),'ci95_nll':interval(samples),
                   'left_relative_ppl_change_percent':float(100*np.expm1(diffs.mean())),
                   'ci95_relative_ppl_percent':interval(100*np.expm1(samples))}
    with args.output.open('x') as f:
        json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'macro':result['macro'],'ppl':result['ppl']},indent=2))


if __name__=='__main__':
    main()
