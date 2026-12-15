"""Continuous single-column feasibility, not integer or quality certification."""
import argparse
import json
from pathlib import Path

import torch


def feasibility(first, second, tokens):
    first = torch.as_tensor(first, dtype=torch.float64)
    second = torch.as_tensor(second, dtype=torch.float64)
    if first.ndim != 2 or first.shape != second.shape or first.shape[0] < 2 or tokens <= 1:
        raise ValueError('aligned multi-segment channel arrays and token count > 1 required')
    if not torch.isfinite(first).all() or not torch.isfinite(second).all():
        raise ValueError('finite moments required')
    other = (tokens * second - first.square()) / (tokens - 1)
    if (other < -1e-5 * second.abs().clamp_min(1e-10)).any():
        raise ValueError('inconsistent first-token and sequence moments')
    other = other.clamp_min(0)
    z2 = first.square().mean(0)
    coefficient = first.mean(0) / z2.clamp_min(1e-30)
    error = (first * coefficient - 1).square().mean(0)
    leak = other.mean(0) * coefficient.square()
    loo_error, loo_leak = [], []
    for held in range(first.shape[0]):
        training = torch.arange(first.shape[0]) != held
        a = first[training].mean(0) / first[training].square().mean(0).clamp_min(1e-30)
        loo_error.append((first[held] * a - 1).square())
        loo_leak.append(other[held] * a.square())
    return {'coefficient': coefficient, 'fit_error': error, 'other_token_leakage': leak,
            'total_other_token_leakage': leak * (tokens - 1),
            'loo_fit_error': torch.stack(loo_error).mean(0),
            'loo_other_token_leakage': torch.stack(loo_leak).mean(0),
            'first_values': first, 'other_second_moment': other}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    source = json.loads(args.input.read_text())
    result = {'input': str(args.input), 'scope': __doc__, 'layers': {}}
    for layer in sorted({r['layer'] for r in source['records']}):
        rows = sorted([r for r in source['records'] if r['layer'] == layer], key=lambda r: r['segment'])
        if len({r['token_count'] for r in rows}) != 1:
            raise ValueError('mixed token counts')
        stats = feasibility([r['first_token'] for r in rows], [r['second_moment'] for r in rows], rows[0]['token_count'])
        def column(j):
            return {'column': j, **{k: float(v[j]) for k,v in stats.items() if v.ndim == 1},
                    'first_values': stats['first_values'][:,j].tolist(),
                    'other_second_moments': stats['other_second_moment'][:,j].tolist()}
        # This is a descriptive ordering under an explicitly unit-weighted objective,
        # not a selected deployable channel or a tuned loss coefficient.
        order = torch.argsort(stats['fit_error'] + stats['other_token_leakage'], stable=True)[:10].tolist()
        result['layers'][str(layer)] = {'channel_396': column(396), 'descriptive_unit_sum_top10': [column(j) for j in order]}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k:v['channel_396'] for k,v in result['layers'].items()}, indent=2))


if __name__ == '__main__':
    main()
