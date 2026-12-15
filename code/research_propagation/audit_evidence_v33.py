"""CPU-only, source-level completion audit; does not certify model risk or TeX layout."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

from research_propagation.audit_paper_sources import collect_tex_sources, _brace_balance
from research_propagation.audit_set_predictions import audit
from research_propagation.certification_distribution_audit import summarize

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'code/research_propagation/results'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    evidence = {}
    hashes = {}

    def read(path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def stream(path):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        assert rows[-1]['type'] == 'complete', path
        return rows

    def quality(directory):
        ppl = read(directory / 'wikitext2_ppl_full.json')
        acc = read(directory / 'six_tasks_full.json')
        expected_segments = 141 if 'llama' in str(directory).lower() else 146
        assert ppl['seqlen'] == 2048 and ppl['segments'] == expected_segments
        assert acc['complete'] and len(acc['task_metrics']) == 6
        mean = sum(v['primary_score'] for v in acc['task_metrics'].values()) / 6
        assert math.isclose(mean, acc['macro_average_accuracy'], abs_tol=1e-12)
        return dict(ppl=ppl['perplexity'], macro_percent=100*mean, segments=ppl['segments'])

    controls = {
        '4b': ('selection_controls_20260907-123500', 'direct_search_20260907-135143',
               'cirs_paired_replay_20260907-145232', 702, 4.391757377408917),
        '14b': ('crossscale_qwen14b_20260907-182000', 'crossscale_qwen14b_20260907-182000',
                'crossscale_qwen14b_20260907-182000/cirs_replay', 856, 4.502705035821573),
        'llama8b': ('crossscale_llama8b_20260907-182000', 'crossscale_llama8b_20260907-182000',
                    'crossscale_llama8b_20260907-182000/cirs_replay', 564, 4.830352055813963),
    }
    for name, (mechanism, direct, replay, budget, bits) in controls.items():
        base, direct, replay = RESULTS/mechanism, RESULTS/direct, RESULTS/replay
        manifest = read(base/'manifest.json')
        source_path = Path(manifest['source'])
        source = read(source_path)
        assert hashes[str(source_path.relative_to(ROOT))] == manifest['source_sha256']
        assert sum(manifest['budget']['cirs'].values()) == budget
        sets = manifest['independent_mechanism_sets']
        assert Counter(map(len, sets)) == {3:10, 4:10, 6:10, 8:10, 12:10}
        assert not ({tuple(sorted(s)) for s in sets} &
                    {tuple(sorted(s['blocks'])) for s in source['exact_screen_results']})
        measured = [r for r in stream(base/'independent_measurements.jsonl') if r['type']=='measurement']
        assert {tuple(r['blocks']) for r in measured} == {tuple(s) for s in sets}
        assert len(measured) == 50
        source['exact_screen_results'] = [dict(blocks=r['blocks'], exact_screen_risk=r['risk']) for r in measured]
        fresh = audit(source)
        saved = read(base/'independent_prediction_audit.json')
        assert fresh['summary'] == saved['summary']
        direct_rows = [r for r in stream(direct/'direct_measurements.jsonl') if r['type']=='measurement']
        assert len(direct_rows) == budget
        packed_bits = read(direct/'effective_bitwidth.json')['packed_checkpoint']['effective_average_bits']
        assert math.isclose(packed_bits, bits, abs_tol=1e-12)
        paired = read(replay/'cirs_vs_direct_intervals.json')
        # Recompute from original per-document/segment records, including identity checks.
        target = args.output_dir/f'{name}_paired_recomputed.json'
        subprocess.run([sys.executable, '-m', 'research_propagation.paired_quality_intervals',
                        '--left', str(replay), '--right', str(direct), '--output', str(target)], check=True,
                       stdout=subprocess.DEVNULL)
        recomputed = read(target)
        assert recomputed == paired
        evidence[name] = dict(direct=quality(direct), cirs=quality(replay),
                              queries=budget, actual_bits=packed_bits,
                              independent_nll=fresh['summary']['all']['risks']['mean_nll'],
                              paired_macro=paired['macro'], paired_ppl=paired['ppl'])

    additive = RESULTS/'selection_controls_20260907-123500'
    assert len([r for r in stream(additive/'additive_measurements.jsonl') if r['type']=='measurement']) == 666
    evidence['additive_4b'] = quality(additive)
    for name in ('tessera', 'autoround'):
        directory = RESULTS/f'parent_pair_{name}_anchor_20260907-153326'
        source = read(directory/'interaction_risk_selection.json')
        assert len(source['singleton_risks']) == 36 and len(source['pair_interactions']) == 630
        assert len(source['exact_screen_results']) == 36
        evidence[f'parent_{name}'] = quality(directory)
        bits = read(directory/'effective_bitwidth.json')['packed_checkpoint']['effective_average_bits']
        assert math.isclose(bits, controls['4b'][-1], abs_tol=1e-12)

    distributions = []
    for directory in ('certification_distribution_20260907-181000', 'bounded_margin_audit_20260908-022500'):
        base = RESULTS/directory
        manifest = read(base/'manifest.json')
        rows = [r for r in stream(base/'run/segment_risks.jsonl') if r['type']=='measurement']
        saved = read(base/'run/summary.json')
        assert len(rows) == 1176 and len(saved['results']) == 140
        assert summarize(rows, manifest) == saved['results']
        distributions.append((rows, saved['results']))
    legacy, bounded = distributions
    assert read(RESULTS/'bounded_margin_audit_20260908-022500/manifest.json')['risk']['clip_margin_violation']
    for old, new in zip(legacy[0], bounded[0], strict=True):
        assert {k:v for k,v in old.items() if k!='risk'} == {k:v for k,v in new.items() if k!='risk'}
        for field in ('mean_nll', 'tokens', 'confident_tokens', 'confident_flips'):
            assert old['risk'][field] == new['risk'][field]
        assert 0 <= new['risk']['mean_margin_violation'] <= min(4, old['risk']['mean_margin_violation'])
    changes = [dict(model=a['model'], window=a['window'], segments=a['segments'])
               for a,b in zip(legacy[1], bounded[1], strict=True)
               if a['finite_resolution_gate']['accepted'] != b['finite_resolution_gate']['accepted']]
    assert changes == [dict(model='cirs', window='c4_1', segments=16)]
    evidence['risk_audit'] = dict(measurements_each=1176, gates_each=140, changed=changes,
                                caveat='Historical JSON confidence fields are conditional formula outputs, not validated guarantees.')
    points = [r for r in stream(RESULTS/'cost_curve_20260907-183000/measurements.jsonl') if r['type']=='point']
    assert len(points) == 11 and len({tuple(p['accepted_blocks']) for p in points}) == 8
    for p in points:
        assert len(p['test']['segment_results']) == 146
        if p['action_queries'] == 702:
            expected = {'cirs':evidence['4b']['cirs'], 'direct':evidence['4b']['direct'],
                        'additive':evidence['additive_4b']}[p['method']]['ppl']
            assert math.isclose(p['test']['perplexity'], expected, abs_tol=1e-8)
    evidence['cost_points'] = [{k:p[k] for k in ('method','action_queries','accepted_blocks')} |
                              {'ppl':p['test']['perplexity']} for p in points]
    sources = collect_tex_sources(ROOT/'qdq_trust_v33.tex')
    text = '\n'.join(p.read_text() for p in sources)
    assert all(_brace_balance(p.read_text()) == 0 for p in sources)
    keys = set(re.findall(r'@\w+\s*\{\s*([^,]+),', (ROOT/'references.bib').read_text()))
    citations = [k.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', text) for k in group.split(',')]
    assert set(citations) <= keys
    for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', text):
        assert (ROOT/name).is_file()
    assert all('_v33' in p.name or 'template' in p.parts for p in sources)
    assert '保证已撤回' in text
    evidence['manuscript'] = dict(sources=[str(p.relative_to(ROOT)) for p in sources],
                                  citations=citations, static_checks_passed=True,
                                  latex_compiler=shutil.which('xelatex'), compiled=False)
    import fitz
    document = fitz.open(ROOT/'img/cost_curve_v26.pdf')
    document[0].get_pixmap(matrix=fitz.Matrix(2,2)).save(args.output_dir/'cost_curve_preview.png')
    with (args.output_dir/'audit.json').open('x') as out:
        json.dump(dict(evidence=evidence, sha256=hashes), out, indent=2)
    print(json.dumps(evidence, indent=2))


if __name__ == '__main__':
    main()
