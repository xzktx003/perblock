"""Freeze budget-prefix proposals before opening their test-set outcomes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'code/research_propagation/results'


def prefix_curve(measurements, baseline, setup_queries, budgets):
    best = None
    points = []
    for number, row in enumerate(measurements, 1):
        risk = row['risk']
        safe = (baseline['mean_nll'] - risk['mean_nll'] >= 1e-5 and
                risk['mean_margin_violation'] <= baseline['mean_margin_violation'] and
                risk['confident_flips'] <= baseline['confident_flips'])
        rank = lambda x: (x['risk']['mean_nll'], len(x['blocks']), x['blocks'])
        if safe and (best is None or rank(row) < rank(best)):
            best = row
        queries = setup_queries + number
        if queries in budgets:
            points.append(dict(action_queries=queries, blocks=[] if best is None else best['blocks'],
                               screen_nll=baseline['mean_nll'] if best is None else best['risk']['mean_nll']))
    if {p['action_queries'] for p in points} != set(budgets):
        raise ValueError('requested budget not covered by measurements')
    return points


def main():
    source_path = RESULTS / 'qwen3_4b_w3_interaction_risk_stratified_8x24_20260905/interaction_risk_selection.json'
    source = json.loads(source_path.read_text())
    base = source['screen_anchor_risk']
    points = []
    hashes = {str(source_path): hashlib.sha256(source_path.read_bytes()).hexdigest()}
    for method, path, setup in [
        ('additive', RESULTS/'selection_controls_20260907-123500/additive_measurements.jsonl', 36),
        ('direct', RESULTS/'direct_search_20260907-135143/direct_measurements.jsonl', 0),
    ]:
        raw = path.read_bytes()
        records = [json.loads(line) for line in raw.splitlines()]
        if records[-1]['type'] != 'complete':
            raise ValueError('incomplete source')
        measurements = [r for r in records if r['type'] == 'measurement']
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        points += [dict(method=method, **point) for point in prefix_curve(measurements, base, setup, [180,360,540,702])]
    exact = [dict(blocks=r['blocks'], risk=r['exact_screen_risk']) for r in source['exact_screen_results']]
    points += [dict(method='cirs', **point) for point in prefix_curve(exact, base, 666, [678,690,702])]
    result = dict(source=str(source_path), frozen_artifact_sha256=hashes,
                  risk=dict(temperature=.65, margin_cap=4., fragile_threshold=1.),
                  points=points, certification_segments=24, screen_segments=8, seqlen=2048,
                  interpretation='Retrospective prefix proposals from actual measurement order; no refitting beam or '
                  'stratification for reduced budgets. Full-budget outcomes were already known; intermediate '
                  'test outcomes are not used to select proposals. CIRS pays 666 queries before exact-set validation. '
                  'Logical queries count cache hits; parent generation and teacher/anchor/certification costs are separate.')
    output = RESULTS/'cost_curve_20260907-183000/manifest.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
