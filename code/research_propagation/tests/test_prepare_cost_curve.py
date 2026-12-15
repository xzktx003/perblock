import pytest
from research_propagation.prepare_cost_curve import prefix_curve


def test_prefix_freeze_ignores_later_better_and_unsafe_sets():
    base=dict(mean_nll=3., mean_margin_violation=1., confident_flips=10)
    rows=[dict(blocks=[i],risk=dict(mean_nll=nll,mean_margin_violation=margin,confident_flips=9))
          for i,nll,margin in [(0,2.9,.9),(1,2.,1.1),(2,2.5,.8)]]
    points=prefix_curve(rows,base,36,[37,38,39])
    assert [p['blocks'] for p in points]==[[0],[0],[2]]
    with pytest.raises(ValueError):
        prefix_curve(rows,base,36,[40])
