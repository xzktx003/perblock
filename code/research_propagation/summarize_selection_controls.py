"""Summarize frozen control certification and independent mechanism risks."""
import argparse
import hashlib
import json
from pathlib import Path

from research_propagation.audit_set_predictions import audit
from research_propagation.certify_finite_resolution_risk import resolution_gate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    args = p.parse_args()
    root = args.root
    manifest_raw = (root/'manifest.json').read_bytes()
    manifest = json.loads(manifest_raw)
    source = json.loads(Path(manifest['source']).read_text())
    digest = hashlib.sha256(manifest_raw).hexdigest()
    def read(name, expected):
        rows = [json.loads(line) for line in (root/name).read_text().splitlines()]
        if rows[0]['manifest_sha256'] != digest or rows[-1].get('type') != 'complete':
            raise ValueError('incomplete measurements or hash mismatch')
        measured = [r for r in rows if r['type'] == 'measurement']
        if [r['blocks'] for r in measured] != expected:
            raise ValueError('sets differ from frozen manifest')
        return rows[0], measured
    proposal = json.loads((root/'frozen_additive_proposal.json').read_text())
    head, cert = read('additive_certification.jsonl', [proposal['proposed_blocks']])
    gate = resolution_gate(head['anchor_risk'], cert[0]['risk'], confidence_delta=.05, margin_cap=4., min_nll_improvement=1e-5)
    selection = {'method': 'additive_equal_query_control', 'anchor': source['anchor'], 'candidate': source['candidate'],
                 'proposed_blocks': proposal['proposed_blocks'],
                 'accepted_blocks': proposal['proposed_blocks'] if gate['accepted'] else [],
                 'gate': gate, 'test_metrics_used': False}
    with (root/'additive_selection.json').open('x') as f:
        json.dump(selection, f, indent=2)
        f.write('\n')
    _, independent = read('independent_measurements.jsonl', manifest['independent_mechanism_sets'])
    source['exact_screen_results'] = [{'blocks': r['blocks'], 'exact_screen_risk': r['risk']} for r in independent]
    result = audit(source)
    result['interpretation'] = 'score-independent, pre-frozen held-out combinations on the SAME screen text; not held-out text or cross-distribution evidence'
    result['manifest_sha256'] = digest
    with (root/'independent_prediction_audit.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'certification': gate, 'independent': result['summary']}, indent=2))


if __name__ == '__main__':
    main()
