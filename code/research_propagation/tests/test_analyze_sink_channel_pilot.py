from research_propagation.analyze_sink_channel_pilot import selected_physical_tuples, state_for_alias


def test_selected_physical_tuples_maps_frozen_global_ids():
    layout = [
        {"module": "m0", "start": 0, "stop": 2, "indices": [4, 5], "directions": [-1, 1]},
        {"module": "m1", "start": 2, "stop": 3, "indices": [9], "directions": [-1]},
    ]
    frozen = {"selections": {"r": {"global_ids": [2, 0]}}}
    assert selected_physical_tuples(frozen, layout, "r") == [("m1", 9, -1), ("m0", 4, -1)]


def test_state_for_alias_resolves_and_rejects_missing_alias():
    summary = {"aliases": {"x": "unique_0"}, "state_results": {"unique_0": {"ppl": {}}}}
    assert state_for_alias(summary, "x") == {"ppl": {}}
