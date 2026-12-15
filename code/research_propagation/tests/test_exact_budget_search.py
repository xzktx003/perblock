import pytest
from research_propagation.exact_budget_search import exact_budget_search


def risk(nll):
    return dict(mean_nll=nll, mean_margin_violation=0., confident_flips=0)


def test_budget_dedup_and_harmful_singles_can_form_good_pair():
    calls=[]
    def oracle(s):
        calls.append(s)
        return risk(8 if s==(0,1) else 11)
    result=exact_budget_search([0,1,2],risk(10),oracle,budget=6,width=3,max_size=2)
    assert result['proposed_blocks']==[0,1]
    assert len(calls)==len(set(calls))==6
    assert result['budget_exhausted']


def test_no_safe_set_returns_anchor_and_fails_on_nonfinite():
    r=exact_budget_search([0,1],risk(10),lambda s:risk(11),budget=20)
    assert r['proposed_blocks']==[] and r['queries']==3
    with pytest.raises(ValueError,match='nonfinite'):
        exact_budget_search([0],risk(10),lambda s:risk(float('nan')))
