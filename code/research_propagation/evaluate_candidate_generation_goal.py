"""Fail-closed numerical gate for prospective candidate-generation comparisons.

This gate checks a summarized manifest, not raw provenance. A separate source
audit and passing regression suite are required by the workflow before completion.
"""
import argparse
import json
import math
from pathlib import Path


def evaluate(manifest):
    failures = []
    outcomes = []
    conditions = manifest.get('conditions', [])
    if len(conditions) < 2 or len({c.get('model') for c in conditions}) < 2:
        failures.append('two distinct model conditions required')
    for condition in conditions:
        name = condition.get('model', '<missing>')
        local = []
        try:
            baseline = condition['full_generation']
            proposed = condition['demand_driven']
            controls = condition['controls']
            if not {'anchor_only', 'matched_budget_simple'} <= set(controls):
                local.append('required controls missing')
            if condition['candidate_generation_decision_inputs_include_trained_candidates']:
                local.append('candidate-generation scope used already trained candidates')
            if not condition['post_generation_selection_uses_trained_candidates']:
                local.append('post-generation selector did not evaluate the generated candidates')
            if not condition['selection_frozen_before_quality_test']:
                local.append('selection was not frozen before quality evaluation')
            if proposed['generated_blocks'] <= 0:
                local.append('anchor-only return is not a new method')
            def number(value):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError('nonfinite number')
                return value
            def incremental(run):
                parts = [number(run['seconds'][stage]) for stage in
                         ('diagnosis', 'candidate_generation', 'selection', 'packing')]
                if min(parts) < 0:
                    raise ValueError('negative stage time')
                return sum(parts)
            old_time, new_time = incremental(baseline), incremental(proposed)
            old_steps = number(baseline['optimization_block_steps'])
            new_steps = number(proposed['optimization_block_steps'])
            anchor_time = number(condition['anchor_generation_seconds'])
            if min(old_time, old_steps) <= 0 or min(new_steps, anchor_time) < 0:
                raise ValueError('invalid cost denominator or negative cost')
            step_ratio, time_ratio = new_steps/old_steps, new_time/old_time
            if step_ratio > .70:
                local.append('candidate block-step reduction below 30 percent')
            if time_ratio > .80:
                local.append('incremental time reduction below 20 percent')
            if abs(number(baseline['actual_bits'])-number(proposed['actual_bits'])) > 1e-6:
                local.append('actual bitwidth differs')
            intervals = condition['paired_quality']
            ppl_low, ppl_high = map(number, intervals['relative_ppl_change_percent_ci95'])
            acc_low, acc_high = map(number, intervals['macro_difference_pp_ci95'])
            if ppl_low > ppl_high or acc_low > acc_high:
                raise ValueError('reversed confidence interval')
            if ppl_high > .5:
                local.append('PPL noninferiority not established')
            if acc_low < -.3:
                local.append('accuracy noninferiority not established')
            outcomes.append(dict(model=name, block_step_ratio=step_ratio,
                                 incremental_time_ratio=time_ratio,
                                 total_time_ratio=(anchor_time+new_time)/(anchor_time+old_time)))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
            local.append(f'missing/invalid evidence: {error}')
        failures.extend(f'{name}: {item}' for item in local)
    return dict(numerical_gate_passed=not failures, failures=failures, conditions=outcomes,
                scope='summary numerical gate only; raw provenance, control quality, regression tests and paper audit still required')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    if not args.manifest.is_file():
        print(json.dumps(dict(numerical_gate_passed=False, failures=['prospective evidence manifest missing'])))
        raise SystemExit(1)
    result = evaluate(json.loads(args.manifest.read_text()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['numerical_gate_passed'] else 1)


if __name__ == '__main__':
    main()
