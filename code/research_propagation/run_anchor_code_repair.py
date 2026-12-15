"""One-GPU pilot of sparse packed-code repair with matched edit-budget controls."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from research_propagation.anchor_code_repair import (
    unpack_weight_codes, pack_weight_codes, neighbour_scores, choose_neighbours,
    choose_energy_limited_neighbours, choose_group_matched_task_neighbours,
    choose_response_matched_task_neighbours,
)
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.select_counterfactual_blocks import load_checkpoint


def mean_nll(model, segments):
    values = []
    with torch.no_grad():
        for ids in segments:
            logits = model(input_ids=ids.to('cuda:0'), use_cache=False).logits
            values.append(float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                                 ids[:, 1:].to('cuda:0').reshape(-1))))
    return {'mean_nll': sum(values) / len(values), 'segment_nll': values}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--anchor', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--blocks', type=int, nargs='+', default=[0, 7, 14, 21, 28, 35])
    p.add_argument('--code-fraction', type=float, default=0.0001)
    p.add_argument('--train-offset', type=int, default=0)
    p.add_argument('--screen-offset', type=int, default=40)
    p.add_argument('--audit-offset', type=int, default=48)
    p.add_argument('--energy-control', action='store_true')
    p.add_argument('--group-matched-control', action='store_true')
    p.add_argument('--response-matched-control', action='store_true')
    p.add_argument('--response-energy-match-tolerance', type=float, default=0.10)
    p.add_argument('--fixed-patch-evaluation', action='store_true')
    p.add_argument('--fixed-order', action='store_true')
    args = p.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible or torch.cuda.device_count() != 1:
        raise ValueError('exactly one GPU required')
    if not 0 < args.code_fraction <= 0.01 or len(set(args.blocks)) != len(args.blocks):
        raise ValueError('invalid edit fraction or duplicated blocks')
    if min(args.train_offset, args.screen_offset, args.audit_offset) < 0:
        raise ValueError('segment offsets must be nonnegative')
    if args.group_matched_control and args.response_matched_control:
        raise ValueError('select only one group-matched task control')
    if (not math.isfinite(args.response_energy_match_tolerance)
            or not 0.0 <= args.response_energy_match_tolerance < 1.0):
        raise ValueError('response-energy-match tolerance must be finite and in [0, 1)')
    if args.fixed_patch_evaluation and not (args.group_matched_control or args.response_matched_control):
        raise ValueError('fixed patch evaluation requires a matched task control')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = {'method': 'anchor-sparse-integer-neighbour-pilot', 'source': args.source,
                'anchor': str(args.anchor.resolve()), 'blocks': args.blocks,
                'code_fraction': args.code_fraction, 'bits': 3, 'group_size': 128,
                'train_segments': list(range(args.train_offset, args.train_offset + 4)),
                'screen_segments': list(range(args.screen_offset, args.screen_offset + 4)),
                'audit_segments': list(range(args.audit_offset, args.audit_offset + 8)), 'seqlen': 2048,
                'rules': (['joint', 'response_matched_task'] if args.fixed_patch_evaluation
                          and args.response_matched_control else
                          ['joint', 'group_matched_task'] if args.fixed_patch_evaluation else
                          ['joint', 'task_only', 'local_error']
                          + (['task_energy_budget'] if args.energy_control else [])
                          + (['group_matched_task'] if args.group_matched_control else [])
                          + (['response_matched_task'] if args.response_matched_control else [])),
                'response_energy_match_tolerance': args.response_energy_match_tolerance,
                'fixed_patch_evaluation': args.fixed_patch_evaluation,
                'fixed_order': args.fixed_order, 'physical_gpu': visible,
                'frozen_at_unix': time.time(), 'source_sha256': {
                    name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ('run_anchor_code_repair.py', 'anchor_code_repair.py')}}
    (args.output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    data_preparation_started = time.perf_counter()
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    sequences = {}
    if set(protocol['screen_segments']) & set(protocol['audit_segments']):
        raise ValueError('screen/audit overlap')
    for split, indices in [
        ('train', range(args.train_offset, args.train_offset + 4)),
        ('validation', range(max(args.audit_offset + 8, args.screen_offset + 4))),
    ]:
        data = load_dataset('wikitext', 'wikitext-2-raw-v1', split=split)
        ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
        sequences[split] = [ids[:, i * 2048:(i + 1) * 2048] for i in indices]
        if any(x.shape[1] != 2048 for x in sequences[split]):
            raise ValueError('insufficient text for frozen segment protocol')
    data_preparation_seconds = time.perf_counter() - data_preparation_started
    protocol['input_segment_sha256'] = {
        'train': [hashlib.sha256(segment.numpy().tobytes()).hexdigest()
                  for segment in sequences['train']],
        'screen': [hashlib.sha256(segment.numpy().tobytes()).hexdigest()
                   for segment in sequences['validation'][args.screen_offset:args.screen_offset + 4]],
        'audit': [hashlib.sha256(segment.numpy().tobytes()).hexdigest()
                  for segment in sequences['validation'][args.audit_offset:args.audit_offset + 8]],
    }
    (args.output_dir / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    model_load_started = time.perf_counter()
    source = AutoModelForCausalLM.from_pretrained(args.source, dtype=torch.bfloat16,
                                                low_cpu_mem_usage=True).eval()
    anchor, _ = load_checkpoint(str(args.anchor), loader='transformers', dtype=torch.bfloat16,
                                device=torch.device('cuda:0'), gptq_backend='torch')
    model_load_seconds = time.perf_counter() - model_load_started
    for parameter in anchor.parameters():
        parameter.requires_grad_(False)
    modules = {name: module for name, module in anchor.named_modules()
               if hasattr(module, 'qweight') and name.startswith('model.layers.')
               and int(name.split('.')[2]) in args.blocks}
    if not modules or {int(name.split('.')[2]) for name in modules} != set(args.blocks):
        raise ValueError('selected blocks do not expose quantized modules')
    stats, handles = {}, []
    originals = {name: m.qweight.detach().cpu().clone() for name, m in modules.items()}
    torch.cuda.reset_peak_memory_stats()

    def hook_for(name):
        def hook(_module, inputs, output):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            if not output.requires_grad:
                output.requires_grad_(True)
            def backward(gradient):
                nonlocal stats
                grad = gradient.detach().reshape(-1, gradient.shape[-1]).float()
                weight_gradient = (grad.t() @ x).cpu()
                energy = x.square().mean(dim=0).cpu()
                if name not in stats:
                    stats[name] = {'gradient': weight_gradient, 'energy': energy}
                else:
                    stats[name]['gradient'].add_(weight_gradient)
                    stats[name]['energy'].add_(energy)
                return gradient
            output.register_hook(backward)
        return hook

    gradient_started = time.perf_counter()
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook_for(name)))
        for ids in sequences['train']:
            ids = ids.to('cuda:0')
            logits = anchor(input_ids=ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
            loss.backward()
            del loss, logits
    finally:
        for handle in handles:
            handle.remove()
    gradient_capture_seconds = time.perf_counter() - gradient_started
    patches = {rule: {} for rule in protocol['rules']}
    scores = {rule: [] for rule in protocol['rules']}
    joint_reference = {}
    joint_response_reference = {}
    for name, module in modules.items():
        if module.bits != 3 or module.group_size != 128:
            raise ValueError('pilot requires W3/G128')
        if hasattr(module, 'g_idx'):
            expected = torch.arange(module.infeatures, device=module.g_idx.device) // 128
            if not torch.equal(module.g_idx.long(), expected):
                raise ValueError('noncontiguous group mapping unsupported')
        codes = unpack_weight_codes(originals[name])
        if not torch.equal(pack_weight_codes(codes), originals[name]):
            raise RuntimeError('zero-edit packed roundtrip failed')
        zero_offset = 1 if type(module).__module__.endswith('qlinear_torch_zp') else 0
        if type(module).__module__ not in ('auto_round_extension.torch.qlinear_torch_zp',
                                           'auto_round_extension.torch.qlinear_torch'):
            raise ValueError(f'unsupported packed backend {type(module).__module__}')
        zeros = _unpack_zero_codes(module.qzeros.cpu(), bits=3, out_features=module.outfeatures).t() + zero_offset
        proposals = neighbour_scores(codes, module.scales, zeros,
                                     source.get_submodule(name).weight.detach().to('cuda:0'),
                                     (stats[name]['gradient'] / 4).to('cuda:0'),
                                     stats[name]['energy'] / 4, 128)
        budget = max(1, math.floor(codes.numel() * args.code_fraction))
        step = module.scales.detach().float().t().repeat_interleave(128, dim=1)
        energy = step.square() * (stats[name]['energy'] / 4).to('cuda:0').reshape(1, -1)
        joint_energy = None
        joint_weight_energy = None
        for rule in protocol['rules']:
            if rule == 'task_energy_budget':
                edited, row = choose_energy_limited_neighbours(codes, proposals, budget, energy, joint_energy)
            elif rule == 'group_matched_task':
                if name not in joint_reference:
                    raise RuntimeError('joint reference must be constructed before its matched control')
                edited, row = choose_group_matched_task_neighbours(
                    codes, proposals, joint_reference[name], module.scales, module.group_size
                )
            elif rule == 'response_matched_task':
                if name not in joint_response_reference:
                    raise RuntimeError('joint response actions must precede their matched control')
                edited, row = choose_response_matched_task_neighbours(
                    codes, proposals, joint_response_reference[name], module.scales,
                    energy, module.group_size, args.response_energy_match_tolerance
                )
            else:
                edited, row = choose_neighbours(codes, proposals, budget, rule)
            changed = edited.to('cuda:0') != codes.to('cuda:0')
            row['response_displacement_energy'] = float(energy[changed].double().sum())
            row['weight_displacement_energy'] = float(step[changed].double().square().sum())
            row['maximum_weight_step'] = float(step[changed].abs().max()) if changed.any() else 0.0
            if rule == 'joint':
                joint_reference[name] = changed.reshape(
                    codes.shape[0], codes.shape[1] // module.group_size, module.group_size
                ).sum(dim=2).cpu()
                joint_energy = row['response_displacement_energy']
                joint_weight_energy = row['weight_displacement_energy']
                joint_coordinates = torch.nonzero(changed, as_tuple=False).cpu().tolist()
                joint_action_energies = energy[changed].detach().cpu().tolist()
                actions_by_group = {}
                for (output_row, column), action_energy in zip(joint_coordinates, joint_action_energies):
                    direction = int(edited[output_row, column] - codes[output_row, column])
                    key = (output_row, column // module.group_size)
                    actions_by_group.setdefault(key, []).append((column, direction, float(action_energy)))
                joint_response_reference[name] = actions_by_group
            elif rule == 'group_matched_task':
                if joint_energy is None or joint_weight_energy is None:
                    raise RuntimeError('joint displacement statistics must precede matched control')
                row['joint_reference_response_displacement_energy'] = joint_energy
                row['relative_response_displacement_energy_difference'] = (
                    (row['response_displacement_energy'] - joint_energy) / max(abs(joint_energy), 1e-30)
                )
                row['joint_reference_weight_displacement_energy'] = joint_weight_energy
                row['weight_displacement_energy_abs_difference'] = (
                    row['weight_displacement_energy'] - joint_weight_energy
                )
            elif rule == 'response_matched_task':
                if joint_energy is None or joint_weight_energy is None:
                    raise RuntimeError('joint displacement statistics must precede matched control')
                row['joint_reference_response_displacement_energy'] = joint_energy
                row['relative_response_displacement_energy_difference'] = (
                    (row['response_displacement_energy'] - joint_energy) / max(abs(joint_energy), 1e-30)
                )
                row['joint_reference_weight_displacement_energy'] = joint_weight_energy
                row['weight_displacement_energy_abs_difference'] = (
                    row['weight_displacement_energy'] - joint_weight_energy
                )
            patches[rule][name] = pack_weight_codes(edited)
            scores[rule].append({'module': name, 'block': int(name.split('.')[2]), **row})
        del proposals, codes, step, energy, changed
        gc.collect()
    del source, stats
    gc.collect()
    torch.cuda.empty_cache()
    for rule, patch in patches.items():
        save_file({name + '.qweight': value for name, value in patch.items()},
                  str(args.output_dir / f'{rule}_patch.safetensors'))
    (args.output_dir / 'frozen_proposals.json').write_text(json.dumps({
        'frozen_at_unix': time.time(), 'scores': scores,
        'selection_frozen_before_validation': True,
        'patch_sha256': {
            rule: hashlib.sha256((args.output_dir / f'{rule}_patch.safetensors').read_bytes()).hexdigest()
            for rule in patches
        },
        'note': 'Both positive task and diagonal reconstruction gain required only in joint rule; '
                'budgets are caps and actual edit counts may differ. group_matched_task preserves '
                'the exact output-row/quantization-group edit histogram of joint; '
                'response_matched_task also matches each action to a same-row/group task action '
                'within the configured response-energy tolerance.'}, indent=2))

    def apply(patch, blocks=None):
        for name, module in modules.items():
            value = patch[name] if blocks is None or int(name.split('.')[2]) in blocks else originals[name]
            module.qweight.copy_(value.to(module.qweight.device))

    screen = sequences['validation'][args.screen_offset:args.screen_offset + 4]
    audit = sequences['validation'][args.audit_offset:args.audit_offset + 8]
    baseline_screen = mean_nll(anchor, screen)
    baseline_audit = mean_nll(anchor, audit)
    results = {}
    if args.fixed_patch_evaluation:
        for rule, patch in patches.items():
            apply(originals)
            apply(patch)
            measured_screen = mean_nll(anchor, screen)
            measured_audit = mean_nll(anchor, audit)
            apply(originals)
            restored = all(
                torch.equal(modules[name].qweight.detach().cpu(), value)
                for name, value in originals.items()
            )
            if not restored:
                raise RuntimeError(f'qweight restore failed after fixed {rule} replay')
            results[rule] = {
                'accepted_blocks': list(args.blocks),
                'selection_mode': 'fixed_patch_no_screen_selection',
                'screen': measured_screen,
                'audit': measured_audit,
                'audit_relative_ppl_change_percent':
                    100 * math.expm1(measured_audit['mean_nll'] - baseline_audit['mean_nll']),
                'steps': [],
                'edited_codes_proposed': sum(r['edited_codes'] for r in scores[rule]),
                'edited_codes_accepted': sum(r['edited_codes'] for r in scores[rule]),
                'restore_verified_equal': restored,
            }
    else:
        for rule, patch in patches.items():
            apply(originals)
            current = baseline_screen
            accepted, steps = [], []
            block_scores = {b: sum(r['task_predicted_gain'] for r in scores[rule] if r['block'] == b)
                            for b in args.blocks}
            order = sorted(args.blocks) if args.fixed_order else sorted(args.blocks, key=lambda b: (-block_scores[b], b))
            for b in order:
                apply(patch, accepted + [b])
                candidate = mean_nll(anchor, screen)
                passed = candidate['mean_nll'] < current['mean_nll'] - 1e-5
                steps.append({'block': b, 'accepted': passed, 'predicted_gain': block_scores[b],
                              'actual_conditional_gain': current['mean_nll'] - candidate['mean_nll']})
                if passed:
                    accepted.append(b)
                    current = candidate
            apply(patch, accepted)
            # Selection is frozen before audit; audit never changes the selection.
            (args.output_dir / f'{rule}_selection.json').write_text(json.dumps({
                'accepted_blocks': accepted, 'steps': steps, 'frozen_at_unix': time.time()}, indent=2))
            measured_audit = mean_nll(anchor, audit)
            results[rule] = {'accepted_blocks': accepted, 'screen': current, 'audit': measured_audit,
                             'audit_relative_ppl_change_percent':
                             100 * math.expm1(measured_audit['mean_nll'] - baseline_audit['mean_nll']),
                             'steps': steps, 'edited_codes_proposed': sum(r['edited_codes'] for r in scores[rule]),
                             'edited_codes_accepted': sum(r['edited_codes'] for r in scores[rule] if r['block'] in accepted)}
    apply(originals)
    result = {'protocol': protocol, 'baseline_screen': baseline_screen,
              'baseline_audit': baseline_audit, 'results': results,
              'data_preparation_seconds': data_preparation_seconds,
              'model_load_seconds': model_load_seconds,
              'gradient_capture_seconds': gradient_capture_seconds,
              'gradient_and_loading_seconds': model_load_seconds + gradient_capture_seconds,
              'elapsed_seconds': time.perf_counter() - started,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'scope': 'mechanism pilot; no test PPL or six-task quality measured yet; '
                       'fixed layer subset is not a validated acquisition algorithm'}
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
