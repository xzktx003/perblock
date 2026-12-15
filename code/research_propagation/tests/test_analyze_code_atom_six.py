import json

import pytest

from research_propagation.analyze_code_atom_six import compare
from research_propagation.paired_quality_intervals import METRICS


def write_run(root, score):
    (root / 'samples').mkdir(parents=True)
    metrics = {}
    for task, metric in METRICS.items():
        rows = [{'doc_id': i, 'doc_hash': str(i), 'prompt_hash': 'prompt',
                 'target_hash': 'target', metric: score} for i in range(2)]
        (root / 'samples' / f'{task}.jsonl').write_text(
            '\n'.join(json.dumps(row) for row in rows))
        metrics[task] = {'num_examples': 2, 'primary_score': score}
    (root / 'six_tasks_full.json').write_text(json.dumps({
        'complete': True, 'completed_tasks': 6, 'task_metrics': metrics}))


def test_identical_and_known_difference(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    write_run(left, 1)
    write_run(right, 0)
    assert compare(left, left)['macro'] == {'difference_pp': 0, 'ci95_pp': [0, 0]}
    result = compare(left, right)
    assert result['macro'] == {'difference_pp': 100, 'ci95_pp': [100, 100]}
    assert len(result['sample_sha256']) == 12


def test_rejects_incomplete_and_inconsistent_summary(tmp_path):
    left, right = tmp_path / 'left', tmp_path / 'right'
    write_run(left, 1)
    write_run(right, 0)
    path = left / 'six_tasks_full.json'
    summary = json.loads(path.read_text())
    summary['complete'] = False
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='complete six-task'):
        compare(left, right)
    summary['complete'] = True
    summary['task_metrics']['arc_challenge']['primary_score'] = 0
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='sample score mismatch'):
        compare(left, right)
