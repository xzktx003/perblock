import pytest

from research_propagation.sparse_candidate_config import sparse_configuration, PROJECTIONS


def test_sparse_scope_keeps_gaps_in_separate_input_groups():
    config = sparse_configuration([4, 1, 2], 6, 'qwen3')
    assert config['to_quant_block_names'] == [['model.layers.1', 'model.layers.2'], ['model.layers.4']]
    for i in range(6):
        for suffix in PROJECTIONS:
            assert config['layer_config'][f'model.layers.{i}.{suffix}']['bits'] == (3 if i in (1,2,4) else 16)
    assert config['layer_config']['lm_head']['bits'] == 16


@pytest.mark.parametrize('indices', [[], [1,1], [-1], [6], [True], [1.0]])
def test_invalid_scope_is_rejected(indices):
    with pytest.raises(ValueError):
        sparse_configuration(indices, 6, 'llama')


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        sparse_configuration([0], 6, 'unknown')
