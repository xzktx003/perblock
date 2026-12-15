"""Freeze cross-scale independent sets and a matched-query direct-search control."""
import argparse
import hashlib
import json
from pathlib import Path

from research_propagation.prepare_selection_controls import independent_subsets


def prepare(source_path):
    raw = source_path.read_bytes()
    source = json.loads(raw)
    singles = sorted(map(int, source['singleton_risks']))
    counts = dict(singletons=len(singles), pairs=len(source['pair_risks']),
                  exact=len(source['exact_screen_results']))
    if source['screen_segments'] != 8 or source['certification_segments'] != 24:
        raise ValueError('this replication requires the frozen 8/24 protocol')
    budget = sum(counts.values())
    return dict(source=str(source_path.resolve()), source_sha256=hashlib.sha256(raw).hexdigest(),
                model=source['teacher'], seqlen=2048, screen_segments=8, certification_segments=24,
                single_gpu_only=True, seed_ablation=False,
                risk=dict(temperature=0.65, margin_cap=4., fragile_threshold=1.),
                budget=dict(cirs=counts, direct_action_queries=budget, shared_anchor_queries=1,
                            tokens_per_screen_query=8*2047),
                additive_controls=[],
                independent_mechanism_sets=independent_subsets(
                    singles, [r['blocks'] for r in source['exact_screen_results']]),
                direct_search=dict(budget=budget, width=8, max_size=12),
                mechanism_sets_used_for_selection=False,
                interpretation='Prospective replication of frozen 4B rules after seeing 4B outcomes. '
                               'Independent subsets depend only on block indices and exclude previous CIRS exact sets. '
                               'Direct search may reuse only singletons/pairs and cannot read independent measurements.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
