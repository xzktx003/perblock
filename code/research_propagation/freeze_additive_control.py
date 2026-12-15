"""Select one additive control using only frozen screen measurements."""
import argparse
import hashlib
import json
from pathlib import Path


def freeze(manifest, records):
    measurements = [r for r in records if r['type'] == 'measurement']
    expected = [r['blocks'] for r in manifest['additive_controls']]
    if records[-1].get('type') != 'complete' or [r['blocks'] for r in measurements] != expected:
        raise ValueError('incomplete or reordered frozen measurements')
    baseline = records[0]['anchor_risk']
    def safe(r):
        risk = r['risk']
        return (baseline['mean_nll'] - risk['mean_nll'] >= 1e-5
                and risk['mean_margin_violation'] <= baseline['mean_margin_violation']
                and risk['confident_flips'] <= baseline['confident_flips'])
    best = None
    curve = []
    safe_count = 0
    for i, row in enumerate(measurements, 1):
        if safe(row):
            safe_count += 1
            key = lambda r: (r['risk']['mean_nll'], len(r['blocks']), r['blocks'])
            if best is None or key(row) < key(best):
                best = row
        curve.append({'action_queries': 36+i, 'screen_token_evaluations': (37+i)*16376,
                      'best_nll': baseline['mean_nll'] if best is None else best['risk']['mean_nll'],
                      'blocks': [] if best is None else best['blocks']})
    return {'proposed_blocks': [] if best is None else best['blocks'],
            'screen_safe_count': safe_count, 'screen_curve': curve,
            'test_metrics_used': False, 'certification_used': False,
            'interpretation': 'screen-only incumbent curve; not a test-quality cost curve'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--measurements', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    raw = args.manifest.read_bytes()
    records = [json.loads(line) for line in args.measurements.read_text().splitlines()]
    if records[0]['manifest_sha256'] != hashlib.sha256(raw).hexdigest():
        raise ValueError('manifest hash mismatch')
    result = freeze(json.loads(raw), records)
    result.update(manifest_sha256=hashlib.sha256(raw).hexdigest(), measurements_sha256=hashlib.sha256(args.measurements.read_bytes()).hexdigest())
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'proposed_blocks': result['proposed_blocks'], 'safe': result['screen_safe_count']}))


if __name__ == '__main__':
    main()
