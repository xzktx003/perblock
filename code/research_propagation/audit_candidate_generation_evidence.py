"""Fail-closed raw-provenance audit for the sparse candidate-generation goal."""
import argparse
import json
import math
from pathlib import Path
import re

from research_propagation.evaluate_candidate_generation_goal import evaluate
from research_propagation.evaluate_identical_sparse_pair import inference_checkpoint_hashes


def read(path):
    return json.loads(path.read_text())


def close(actual, expected, label, issues, tolerance=1e-6):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance):
        issues.append(f'{label}: manifest={actual}, raw={expected}')


def wall_seconds(log):
    match = re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\d+):(\d+(?:\.\d+)?)',
                      log.read_text(errors='replace'))
    if not match:
        raise ValueError(f'wall time missing from {log}')
    first, second = match.groups()
    return 60*int(first)+float(second)


def audit_qwen4(root, condition, issues):
    diagnostic = read(root/'code/research_propagation/results/pre_generation_diagnostic_20260909-083500.json')
    sparse_gen = read(root/'code/research_propagation/results/repair_bound_pilot_20260909-124200/repair_bound/cost.json')
    sparse_exp = read(root/'code/research_propagation/results/repair_bound_pilot_20260909-124200/repair_bound/candidate/exp_config.json')
    sparse_sel = read(root/'code/research_propagation/results/repair_bound_selection_20260909-124500/repair_bound_selection.json')
    sparse_eval = read(root/'code/research_propagation/results/repair_bound_quality_20260909-124800/lane/evaluation_cost.json')
    sparse_bits = read(root/'code/research_propagation/results/repair_bound_quality_20260909-124800/lane/effective_bitwidth.json')
    intervals = read(root/'code/research_propagation/results/repair_bound_quality_20260909-124800/vs_full_intervals.json')
    full_gen = read(root/'code/research_propagation/results/sparse_candidate_pilot_20260909-084700/full/cost.json')
    full_exp = read(root/'code/research_propagation/results/sparse_candidate_pilot_20260909-084700/full/candidate/exp_config.json')
    full_sel = read(root/'code/research_propagation/results/sparse_pilot_selection_20260909-092200/full_selection.json')
    full_eval = read(root/'code/research_propagation/results/sparse_pilot_quality_20260909-093000/full/evaluation_cost.json')
    full_bits = read(root/'code/research_propagation/results/sparse_pilot_quality_20260909-093000/full/effective_bitwidth.json')
    quality_manifest = read(root/'code/research_propagation/results/repair_bound_quality_20260909-124800/manifest.json')
    proposed, baseline = condition['demand_driven'], condition['full_generation']
    close(proposed['seconds']['diagnosis'], diagnostic['elapsed_seconds'], 'qwen4 diagnosis', issues, .001)
    close(proposed['seconds']['candidate_generation'], sparse_gen['generation_seconds'], 'qwen4 sparse generation', issues)
    close(proposed['seconds']['selection'], sparse_sel['lane_seconds_including_load']+sparse_sel['shared_teacher_seconds_to_charge_each_lane'], 'qwen4 sparse selection', issues)
    close(proposed['seconds']['packing'], sparse_gen['composition_seconds']+sparse_eval['final_composition_seconds'], 'qwen4 sparse packing', issues)
    close(baseline['seconds']['candidate_generation'], full_gen['generation_seconds'], 'qwen4 full generation', issues)
    close(baseline['seconds']['selection'], full_sel['lane_seconds_including_load']+full_sel['shared_teacher_seconds_to_charge_each_lane'], 'qwen4 full selection', issues, .001)
    close(baseline['seconds']['packing'], full_gen['composition_seconds']+full_eval['final_composition_seconds'], 'qwen4 full packing', issues)
    close(proposed['optimization_block_steps'], sparse_exp['candidate_generation_cost']['executed_block_steps'], 'qwen4 sparse steps', issues)
    close(baseline['optimization_block_steps'], full_exp['candidate_generation_cost']['executed_block_steps'], 'qwen4 full steps', issues)
    close(proposed['actual_bits'], sparse_bits['packed_checkpoint']['effective_average_bits'], 'qwen4 sparse bits', issues)
    close(baseline['actual_bits'], full_bits['packed_checkpoint']['effective_average_bits'], 'qwen4 full bits', issues)
    if quality_manifest['frozen_at_unix'] <= sparse_sel['frozen_at_unix']:
        issues.append('qwen4 quality manifest was not frozen after selection')
    if condition['paired_quality']['relative_ppl_change_percent_ci95'] != intervals['ppl']['ci95_relative_ppl_percent']:
        issues.append('qwen4 PPL interval mismatch')
    if condition['paired_quality']['macro_difference_pp_ci95'] != intervals['macro']['ci95_pp']:
        issues.append('qwen4 macro interval mismatch')


def audit_llama(root, condition, issues):
    diagnostic = read(root/'code/research_propagation/results/pre_generation_diagnostic_llama31_8b_20260909-183200.json')
    sparse_gen = read(root/'code/research_propagation/results/repair_bound_llama31_8b_sparse_20260909-200000/repair_bound/cost.json')
    sparse_exp = read(root/'code/research_propagation/results/repair_bound_llama31_8b_sparse_20260909-200000/repair_bound/candidate/exp_config.json')
    sparse_sel = read(root/'code/research_propagation/results/repair_bound_llama31_8b_sparse_selection_20260909-210000/repair_bound_selection.json')
    full_gen = read(root/'code/research_propagation/results/repair_bound_llama31_8b_full_20260909-201500/repair_bound/cost.json')
    full_exp = read(root/'code/research_propagation/results/repair_bound_llama31_8b_full_20260909-201500/repair_bound/candidate/exp_config.json')
    full_sel = read(root/'code/research_propagation/results/repair_bound_llama31_8b_full_selection_20260909-210000/repair_bound_selection.json')
    quality_root = root/'code/research_propagation/results/repair_bound_llama31_8b_quality_20260909-211500'
    quality_manifest = read(quality_root/'manifest.json')
    intervals = read(quality_root/'left_vs_right_intervals.json')
    bits = read(quality_root/'effective_bitwidth.json')['packed_checkpoint']['effective_average_bits']
    proposed, baseline = condition['demand_driven'], condition['full_generation']
    close(proposed['seconds']['diagnosis'], diagnostic['elapsed_seconds'], 'llama diagnosis', issues)
    close(proposed['seconds']['candidate_generation'], sparse_gen['generation_seconds'], 'llama sparse generation', issues)
    close(proposed['seconds']['selection'], sparse_sel['lane_seconds_including_load']+sparse_sel['shared_teacher_seconds_to_charge_each_lane'], 'llama sparse selection', issues)
    close(baseline['seconds']['candidate_generation'], full_gen['generation_seconds'], 'llama full generation', issues)
    close(baseline['seconds']['selection'], full_sel['lane_seconds_including_load']+full_sel['shared_teacher_seconds_to_charge_each_lane'], 'llama full selection', issues)
    close(proposed['optimization_block_steps'], sparse_exp['candidate_generation_cost']['executed_block_steps'], 'llama sparse steps', issues)
    close(baseline['optimization_block_steps'], full_exp['candidate_generation_cost']['executed_block_steps'], 'llama full steps', issues)
    close(proposed['actual_bits'], bits, 'llama sparse bits', issues)
    close(baseline['actual_bits'], bits, 'llama full bits', issues)
    if sparse_sel['accepted_blocks'] != full_sel['accepted_blocks'] or sparse_sel['accepted_blocks'] != [0, 1]:
        issues.append('llama final block sets differ')
    identity_root = root/'code/research_propagation/results/repair_bound_llama31_8b_identity_20260909-211000'
    if inference_checkpoint_hashes(identity_root/'sparse_model') != inference_checkpoint_hashes(identity_root/'full_model'):
        issues.append('llama inference checkpoint identity failed')
    if not quality_manifest.get('evaluation_reused_due_to_bitwise_checkpoint_identity'):
        issues.append('llama reused evaluation is not disclosed')
    if quality_manifest['frozen_at_unix'] <= max(sparse_sel['frozen_at_unix'], full_sel['frozen_at_unix']):
        issues.append('llama quality manifest was not frozen after selections')
    if intervals['ppl']['ci95_relative_ppl_percent'] != [0.0, 0.0] or intervals['macro']['ci95_pp'] != [0.0, 0.0]:
        issues.append('llama identical-model intervals are nonzero')
    # The UI-reported 12.5 s combined composition wall time is conservatively
    # charged in full to each lane; verify that the manifest does not undercount.
    if proposed['seconds']['packing'] < sparse_gen['composition_seconds']+12.5:
        issues.append('llama sparse packing undercounts final composition')
    if baseline['seconds']['packing'] < full_gen['composition_seconds']+12.5:
        issues.append('llama full packing undercounts final composition')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    manifest = read(args.manifest)
    issues = []
    by_model = {row['model']: row for row in manifest['conditions']}
    audit_qwen4(root, by_model['Qwen3-4B-Instruct-2507'], issues)
    audit_llama(root, by_model['Llama-3.1-8B-Instruct'], issues)
    close(by_model['Qwen3-4B-Instruct-2507']['anchor_generation_seconds'],
          wall_seconds(root/'code/research_propagation/results/qwen3_4b_w3_autoround_full_128x2048_i200_20260825/quantize.log'),
          'qwen4 anchor time', issues)
    close(by_model['Llama-3.1-8B-Instruct']['anchor_generation_seconds'],
          wall_seconds(root/'code/research_propagation/results/llama31_8b_w3_autoround_full_128x2048_i200_20260825/quantize.log'),
          'llama anchor time', issues)
    numerical = evaluate(manifest)
    if not numerical['numerical_gate_passed']:
        issues.extend(numerical['failures'])
    result = dict(passed=not issues, issues=issues, numerical=numerical,
                  interpretation='raw artifact audit; Llama duplicate evaluation explicitly reused after byte-identity proof')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
