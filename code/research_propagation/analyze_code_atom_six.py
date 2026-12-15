"""Compare complete frozen six-task runs using existing paired bootstrap helpers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research_propagation.paired_quality_intervals import (
    METRICS, bootstrap_binary_difference, interval, paired_differences,
)


def compare(left: Path, right: Path) -> dict:
    summaries = [json.loads((root / 'six_tasks_full.json').read_text()) for root in (left, right)]
    if not all(s['complete'] and s['completed_tasks'] == 6 for s in summaries):
        raise ValueError('complete six-task results required')
    rng = np.random.default_rng(20260907)
    result = {'left': str(left), 'right': str(right), 'tasks': {}, 'sample_sha256': {}}
    draws, points = [], []
    for task, metric in METRICS.items():
        rows = []
        for root, summary in zip((left, right), summaries):
            path = root / 'samples' / f'{task}.jsonl'
            data = path.read_bytes()
            result['sample_sha256'][str(path)] = hashlib.sha256(data).hexdigest()
            parsed = [json.loads(line) for line in data.splitlines()]
            recorded = summary['task_metrics'][task]
            if len(parsed) != recorded['num_examples']:
                raise ValueError('sample count mismatch')
            if not np.isclose(np.mean([r[metric] for r in parsed]), recorded['primary_score'], atol=1e-12, rtol=0):
                raise ValueError('sample score mismatch')
            rows.append(parsed)
        diff = paired_differences(*rows, metric)
        sample = bootstrap_binary_difference(diff, rng, 10000)
        draws.append(sample)
        points.append(float(diff.mean()))
        result['tasks'][task] = {
            'n': len(diff), 'difference_pp': 100 * float(diff.mean()),
            'ci95_pp': interval(100 * sample),
            'left_only_correct': int((diff == 1).sum()),
            'right_only_correct': int((diff == -1).sum()),
        }
    result['macro'] = {'difference_pp': 100 * float(np.mean(points)),
                       'ci95_pp': interval(100 * np.mean(draws, axis=0))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('anchor', 'nll', 'greedy', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--control-name', default='nll', help='Label for the run supplied through --nll')
    parser.add_argument('--candidate-name', default='greedy', help='Label for the run supplied through --greedy')
    args = parser.parse_args()
    result = {
        'interpretation': 'Exploratory paired empirical bootstrap, 10000 replicates; fixed estimator RNG, not seed ablation; no multiple-comparison correction; repeatedly seen benchmarks do not constitute a new untouched test.',
        'comparisons': {
            f'{args.candidate_name}_minus_{args.control_name}': compare(args.greedy, args.nll),
            f'{args.candidate_name}_minus_anchor': compare(args.greedy, args.anchor),
            f'{args.control_name}_minus_anchor': compare(args.nll, args.anchor),
        },
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value['macro'] for key, value in result['comparisons'].items()}, indent=2))


if __name__ == '__main__':
    main()
