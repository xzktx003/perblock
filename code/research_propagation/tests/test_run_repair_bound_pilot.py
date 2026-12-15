from research_propagation.run_repair_bound_pilot import select_upper_bound_blocks


def test_select_upper_bound_blocks_averages_segmentwise_bounds_and_freezes_sorted_indices():
    diagnostic = {'records': [
        {'blocks': [
            {'block': 0, 'correction_squared_norm': 100., 'gradient_squared_norm': 1.},
            {'block': 1, 'correction_squared_norm': 9., 'gradient_squared_norm': 9.},
            {'block': 2, 'correction_squared_norm': 1., 'gradient_squared_norm': 4.},
        ]},
        {'blocks': [
            {'block': 0, 'correction_squared_norm': 0., 'gradient_squared_norm': 1.},
            {'block': 1, 'correction_squared_norm': 1., 'gradient_squared_norm': 1.},
            {'block': 2, 'correction_squared_norm': 4., 'gradient_squared_norm': 4.},
        ]},
    ]}
    blocks, rows = select_upper_bound_blocks(diagnostic, 2)
    assert blocks == [0, 1]
    assert [row['repair_upper_bound'] for row in rows] == [5., 5., 3.]


def test_select_upper_bound_blocks_rejects_invalid_budget():
    diagnostic = {'records': [{'blocks': [
        {'block': 0, 'correction_squared_norm': 1., 'gradient_squared_norm': 1.},
    ]}]}
    for count in (0, 2):
        try:
            select_upper_bound_blocks(diagnostic, count)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid count accepted')
