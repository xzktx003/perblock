import pytest

from research_propagation.analyze_code_atom_structure import describe, input_width


CONFIG = {'hidden_size': 2560, 'intermediate_size': 9728,
          'num_attention_heads': 32, 'head_dim': 128}


def test_gqa_projection_widths():
    assert input_width('self_attn.o_proj', CONFIG) == 4096
    assert input_width('self_attn.k_proj', CONFIG) == 2560
    assert input_width('mlp.down_proj', CONFIG) == 9728


def test_flattened_coordinate_and_head():
    layout = [{'module': 'self_attn.k_proj', 'start': 0, 'stop': 1,
               'indices': [128 * 2560 + 396], 'directions': [-1]}]
    result = describe(layout, [0], CONFIG)
    assert result['head']['top10'] == [('self_attn.k_proj:head1', 1)]
    assert result['input_column']['top10'] == [('self_attn.k_proj:396', 1)]
    with pytest.raises(ValueError, match='layout mismatch'):
        describe(layout, [1], CONFIG)
