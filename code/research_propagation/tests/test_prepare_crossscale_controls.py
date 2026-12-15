import json
import pytest
from research_propagation.prepare_crossscale_controls import prepare


@pytest.mark.parametrize('depth,pairs,budget', [(40,780,856), (32,496,564)])
def test_budget_and_independent_sets_follow_source_depth(tmp_path, depth, pairs, budget):
    source = dict(singleton_risks={str(i): {} for i in range(depth)},
                  pair_risks={str(i): {} for i in range(pairs)},
                  exact_screen_results=[{'blocks':[0,1,2]}]*36,
                  screen_segments=8, certification_segments=24, teacher='teacher')
    path=tmp_path/'source.json'
    path.write_text(json.dumps(source))
    manifest=prepare(path)
    assert manifest['direct_search']['budget']==budget
    assert len(manifest['independent_mechanism_sets'])==50
    assert [0,1,2] not in manifest['independent_mechanism_sets']
    assert not manifest['additive_controls']
