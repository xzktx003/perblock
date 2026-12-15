"""Freeze additive-search controls and score-independent mechanism subsets."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

from research_propagation.select_interaction_risk_blocks import (
    RISK_KEYS, risk_delta, search_quadratic_subsets, stratified_prediction_sample,
)


def independent_subsets(indices, excluded, per_size=10):
    """Hash order is fixed by index and counter, never by measured risk."""
    used = {tuple(sorted(s)) for s in excluded}
    result = []
    for size in (3, 4, 6, 8, 12):
        if size > len(indices):
            continue
        count = 0
        for counter in range(10000):
            order = sorted(indices, key=lambda i: hashlib.sha256(
                f"mechanism-v1:{size}:{counter}:{i}".encode()).digest())
            subset = tuple(sorted(order[:size]))
            if subset in used:
                continue
            used.add(subset)
            result.append(list(subset))
            count += 1
            if count == per_size:
                break
        if count != per_size:
            raise ValueError("unable to generate unique mechanism sets")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    raw = args.source.read_bytes()
    d = json.loads(raw)
    indices = sorted(map(int, d['singleton_risks']))
    base = d['screen_anchor_risk']
    deltas = {i: risk_delta(d['singleton_risks'][str(i)], base) for i in indices}
    zeros = {pair: dict.fromkeys(RISK_KEYS, 0.0) for pair in itertools.combinations(indices, 2)}
    predictions = search_quadratic_subsets(
        indices, base, deltas, zeros, max_set_size=12, beam_width=256,
        min_nll_improvement=1e-5, max_margin_violation_regression=0,
        max_confident_flip_increase=0)
    # Both methods get 702 action queries: CIRS 36 singles + 630 pairs + 36 exact.
    # The additive baseline may spend its saved pair budget on real set checks.
    controls = stratified_prediction_sample(predictions, 666)
    excluded = [x['blocks'] for x in d['exact_screen_results']] + [x['blocks'] for x in controls]
    independent = independent_subsets(indices, excluded)
    result = {
        'source': str(args.source.resolve()), 'source_sha256': hashlib.sha256(raw).hexdigest(),
        'model': 'Qwen3-4B-Instruct-2507', 'seqlen': 2048,
        'screen_segments': 8, 'certification_segments': 24,
        'single_gpu_only': True, 'seed_ablation': False,
        'risk': {'temperature': 0.65, 'margin_cap': 4.0, 'fragile_threshold': 1.0},
        'budget': {'cirs': {'singletons': 36, 'pairs': 630, 'exact': 36},
                   'additive': {'singletons': 36, 'pairs': 0, 'exact': len(controls)},
                   'shared_anchor_queries': 1, 'tokens_per_screen_query': 8 * 2047},
        'interpretation': 'prospective frozen controls after retrospective diagnosis; not a historical preregistration',
        'additive_controls': controls, 'independent_mechanism_sets': independent,
        'mechanism_sets_used_for_selection': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'controls': len(controls), 'independent': len(independent)}))


if __name__ == '__main__':
    main()
