from copy import deepcopy

from research_propagation.evaluate_candidate_generation_goal import evaluate


def example():
    # Synthetic fixture, never experimental evidence.
    row = dict(model='synthetic_a', anchor_generation_seconds=200,
               candidate_generation_decision_inputs_include_trained_candidates=False,
               post_generation_selection_uses_trained_candidates=True,
               selection_frozen_before_quality_test=True,
               controls={'anchor_only': {}, 'matched_budget_simple': {}},
               full_generation=dict(optimization_block_steps=1000, actual_bits=4.3,
                                    seconds=dict(diagnosis=0, candidate_generation=100,
                                                 selection=20, packing=5)),
               demand_driven=dict(generated_blocks=3, optimization_block_steps=600, actual_bits=4.3,
                                  seconds=dict(diagnosis=10, candidate_generation=50,
                                               selection=10, packing=5)),
               paired_quality=dict(relative_ppl_change_percent_ci95=[-.4,.4],
                                   macro_difference_pp_ci95=[-.2,.6]))
    second = deepcopy(row)
    second['model'] = 'synthetic_b'
    return {'conditions': [row, second]}


def test_gate_accepts_cost_quality_numbers_but_disclaims_provenance():
    result = evaluate(example())
    assert result['numerical_gate_passed']
    assert 'raw provenance' in result['scope']
    assert result['conditions'][0]['total_time_ratio'] > result['conditions'][0]['incremental_time_ratio']


def test_missing_evidence_does_not_pass():
    assert not evaluate({})['numerical_gate_passed']
    payload = example()
    del payload['conditions'][0]['paired_quality']
    assert not evaluate(payload)['numerical_gate_passed']


def test_diagnosis_cost_cannot_be_hidden():
    payload = example()
    payload['conditions'][0]['demand_driven']['seconds']['diagnosis'] = 100
    assert not evaluate(payload)['numerical_gate_passed']


def test_poor_quality_and_nonfinite_values_fail():
    payload = example()
    payload['conditions'][0]['paired_quality']['macro_difference_pp_ci95'] = [-1, 0]
    assert not evaluate(payload)['numerical_gate_passed']
    payload = example()
    payload['conditions'][0]['demand_driven']['actual_bits'] = float('nan')
    assert not evaluate(payload)['numerical_gate_passed']


def test_posthoc_selection_and_anchor_only_fail():
    payload = example()
    payload['conditions'][0]['candidate_generation_decision_inputs_include_trained_candidates'] = True
    payload['conditions'][1]['demand_driven']['generated_blocks'] = 0
    assert not evaluate(payload)['numerical_gate_passed']
