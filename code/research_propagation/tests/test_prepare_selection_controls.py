from research_propagation.prepare_selection_controls import independent_subsets


def test_mechanism_sets_are_unique_balanced_and_exclude_previous_sets():
    first = independent_subsets(list(range(36)), [], 2)
    assert len(first) == 10
    assert len({tuple(s) for s in first}) == 10
    assert all(sum(len(s) == n for s in first) == 2 for n in (3, 4, 6, 8, 12))
    assert first == independent_subsets(list(reversed(range(36))), [], 2)
    second = independent_subsets(list(range(36)), first, 2)
    assert not {tuple(s) for s in first} & {tuple(s) for s in second}
