import pytest
from research_propagation.certification_distribution_audit import aggregate_risks, summarize


def test_aggregation_uses_correct_denominators():
    rows = [dict(tokens=10, confident_tokens=2, confident_flips=1, mean_nll=1., mean_margin_violation=2.),
            dict(tokens=30, confident_tokens=18, confident_flips=2, mean_nll=3., mean_margin_violation=0.)]
    result = aggregate_risks(rows)
    assert result['mean_nll'] == 2.5
    assert result['mean_margin_violation'] == 0.5
    assert result['confident_flip_rate'] == 0.15
    with pytest.raises(ValueError):
        aggregate_risks([])


def test_nested_windows_do_not_mix_models_or_windows():
    manifest = dict(models={'a': {}, 'p': {'anchor': 'a'}}, windows=[{'id': 'w'}],
                    sample_sizes=[1, 2], risk={'margin_cap': 4.})
    rows = []
    for model in ('a', 'p'):
        for i in range(2):
            risk = dict(tokens=2047, confident_tokens=1000, confident_flips=10,
                        mean_nll=2. if model == 'a' else (1. if i == 0 else 4.),
                        mean_margin_violation=0.1)
            rows.append(dict(model=model, window='w', segment=i, risk=risk))
    results = summarize(rows, manifest)
    assert results[0]['strict_accepted']
    assert not results[1]['finite_resolution_gate']['accepted']
    with pytest.raises(ValueError, match='duplicate'):
        summarize(rows + [rows[0]], manifest)
    with pytest.raises(KeyError):
        summarize(rows[:-1], manifest)
