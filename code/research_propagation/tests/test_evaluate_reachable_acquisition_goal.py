from research_propagation.evaluate_reachable_acquisition_goal import lane_cost


def test_lane_cost_charges_probe_only_to_rauba():
    condition = {
        "rauba_final_composition_seconds": 7,
        "full_final_composition_seconds": 8,
    }
    candidate = {
        "cost": {
            "probe_seconds": 2,
            "generation_seconds": 3,
            "composition_seconds": 4,
            "validation_seconds": 5,
        }
    }
    selection = {
        "lane_seconds_including_load": 6,
        "shared_teacher_seconds_to_charge_each_lane": 1,
    }
    assert lane_cost(condition, candidate, selection, full=False) == 28
    assert lane_cost(condition, candidate, selection, full=True) == 27
