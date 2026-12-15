"""Deterministic direct beam search using measured set risks, without a surrogate."""
import math

KEYS = ('mean_nll', 'mean_margin_violation', 'confident_flips')


def exact_budget_search(indices, baseline, oracle, *, budget=702, width=8, max_size=12):
    indices = tuple(sorted(indices))
    if len(set(indices)) != len(indices) or min(budget, width, max_size) < 1:
        raise ValueError('unique indices and positive budgets required')
    measured = {}
    frontier = [()]
    trace = []
    best = ()
    def rank(subset):
        risk = measured[subset]
        return (max(0., risk['mean_margin_violation']-baseline['mean_margin_violation']),
                max(0., risk['confident_flips']-baseline['confident_flips']),
                risk['mean_nll'], len(subset), subset)
    def safe(risk):
        return (baseline['mean_nll']-risk['mean_nll'] >= 1e-5
                and risk['mean_margin_violation'] <= baseline['mean_margin_violation']
                and risk['confident_flips'] <= baseline['confident_flips'])
    for size in range(1, min(max_size, len(indices))+1):
        layer = []
        # Round-robin across parents, then ascending block index. No random restarts.
        for index in indices:
            for parent in frontier:
                if index in parent:
                    continue
                subset = tuple(sorted((*parent, index)))
                if subset in measured:
                    continue
                risk = dict(oracle(subset))
                if not all(math.isfinite(float(risk[k])) for k in KEYS):
                    raise ValueError('nonfinite oracle risk')
                measured[subset] = risk
                layer.append(subset)
                if safe(risk) and (not best or (risk['mean_nll'],len(subset),subset) < (measured[best]['mean_nll'],len(best),best)):
                    best = subset
                trace.append({'query':len(measured), 'blocks':list(subset), 'risk':risk,
                              'incumbent':list(best), 'incumbent_nll':measured[best]['mean_nll'] if best else baseline['mean_nll']})
                if len(measured) >= budget:
                    return {'proposed_blocks':list(best), 'queries':len(measured), 'trace':trace, 'budget_exhausted':True}
        frontier = sorted(layer, key=rank)[:width]
        if not frontier:
            break
    return {'proposed_blocks':list(best), 'queries':len(measured), 'trace':trace, 'budget_exhausted':False}
