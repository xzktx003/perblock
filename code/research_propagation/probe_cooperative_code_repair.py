"""Frozen one-module real-model test of correlated integer-action repair.

No trained parents, no held-out selection, and no model-level safety claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from research_propagation.anchor_code_repair import unpack_weight_codes, pack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.cooperative_code_repair import select_cooperative_actions, select_budget_matched_actions
from research_propagation.run_anchor_code_repair import mean_nll
from research_propagation.select_counterfactual_blocks import load_checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--anchor', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--module', default='model.layers.28.mlp.down_proj')
    p.add_argument('--matched-budget', action='store_true')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
        raise ValueError('one visible GPU required')
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(4)
    protocol = {'source': args.source, 'anchor': args.anchor, 'module': args.module,
                'train_segments': [0, 1, 2, 3], 'audit_segments': [80, 81, 82, 83],
                'seqlen': 2048, 'rows': 128, 'columns_per_row': 16,
                'tokens_per_train_segment': 256, 'maximum_edits_per_row': 2,
                'selection': 'train only; audit never changes patches',
                'matched_budget': args.matched_budget,
                'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                'frozen_at_unix': time.time(), 'code_sha256': {
                    name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ('probe_cooperative_code_repair.py', 'cooperative_code_repair.py')}}
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    from datasets import load_dataset
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    segments = {}
    for split, indices in [('train', range(4)), ('validation', range(80, 84))]:
        data = load_dataset('wikitext', 'wikitext-2-raw-v1', split=split)
        ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
        segments[split] = [ids[:, i*2048:(i+1)*2048] for i in indices]
        if any(x.shape[1] != 2048 for x in segments[split]):
            raise ValueError('insufficient frozen data')
    (args.output / 'data_hashes.json').write_text(json.dumps({
        split: [hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in seq]
        for split, seq in segments.items()}, indent=2))
    source = AutoModelForCausalLM.from_pretrained(args.source, dtype=torch.bfloat16,
                                                 low_cpu_mem_usage=True).eval()
    fp_weight = source.get_submodule(args.module).weight.detach().float().clone()
    del source
    model, _ = load_checkpoint(args.anchor, loader='transformers', dtype=torch.bfloat16,
                              device=torch.device('cuda:0'), gptq_backend='torch')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    module = model.get_submodule(args.module)
    if type(module).__module__ != 'auto_round_extension.torch.qlinear_torch_zp':
        raise ValueError('probe currently supports only explicit +1 zero offset backend')
    if module.bits != 3 or module.group_size != 128:
        raise ValueError('W3/G128 required')
    if hasattr(module, 'g_idx') and not torch.equal(module.g_idx.cpu().long(), torch.arange(module.infeatures)//128):
        raise ValueError('noncontiguous grouping unsupported')
    original = module.qweight.detach().cpu().clone()
    codes = unpack_weight_codes(original)
    if not torch.equal(pack_weight_codes(codes), original):
        raise RuntimeError('zero-edit packed roundtrip mismatch')
    selected_rows = torch.linspace(0, module.outfeatures - 1, 128).long().unique()
    inputs, grads = [], []

    def hook(_module, args_, output):
        x = args_[0].detach().reshape(-1, args_[0].shape[-1]).float()
        inputs.append(x[::8].cpu())
        output.requires_grad_(True)
        def backward(gradient):
            y = gradient.reshape(-1, gradient.shape[-1])[:, selected_rows.to(gradient.device)].float()
            grads.append((y.t() @ x).cpu())
            return gradient
        output.register_hook(backward)

    handle = module.register_forward_hook(hook)
    try:
        for ids in segments['train']:
            ids = ids.to('cuda:0')
            logits = model(input_ids=ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
            loss.backward()
            del loss, logits
    finally:
        handle.remove()
    x = torch.cat(inputs).double()
    gradient = torch.stack(grads).mean(0).double()
    scale = module.scales.detach().cpu().t().repeat_interleave(128, 1)
    zero = (_unpack_zero_codes(module.qzeros.cpu(), bits=3, out_features=module.outfeatures).t()+1).repeat_interleave(128, 1)
    # Match the backend's dequantization dtype, then input dtype conversion.
    weight = (scale * (codes-zero)).to(torch.bfloat16).double()
    residuals = (weight[selected_rows] - fp_weight[selected_rows].double()) @ x.t()
    rules = ('joint', 'shared_budget', 'task_energy') if args.matched_budget else ('joint', 'single', 'diagonal_pair', 'cooperative')
    patches = {rule: codes.clone() for rule in rules}
    records = []
    for k, row in enumerate(selected_rows.tolist()):
        # Frozen bank, same for all rules. Both legal directions are available,
        # including a task-negative action that might compensate another action.
        importance = gradient[k].abs() * scale[row].double().abs()
        columns = torch.argsort(importance, descending=True, stable=True)[:16].tolist()
        candidates, responses, gains, source_gains = [], [], [], []
        for col in columns:
            for direction in (-1, 1):
                if not 0 <= int(codes[row, col]) + direction <= 7:
                    continue
                new = (scale[row, col:col+1] * (codes[row, col:col+1]+direction-zero[row, col:col+1])).to(torch.bfloat16).double()[0]
                delta = new - weight[row, col]
                candidates.append((col, direction))
                responses.append(x[:, col] * delta)
                gains.append(float(-gradient[k, col] * delta))
                r = weight[row, col] - fp_weight[row, col]
                source_gains.append(float(-(2*r*delta + delta.square())))
        u = torch.stack(responses)
        r = residuals[k]
        coord = [c for c, _ in candidates]
        pair = select_cooperative_actions(r, u, gains, coord)
        diagonal = select_cooperative_actions(r, u, gains, coord, include_interactions=False)
        single = select_cooperative_actions(r, u, gains, coord, max_edits=1)
        joint = sorted([i for i in range(len(gains)) if gains[i] > 0 and source_gains[i] > 0],
                       key=lambda i: (-gains[i], i))[:2]
        choices = {'cooperative': pair['indices'], 'diagonal_pair': diagonal['indices'],
                   'single': single['indices'], 'joint': joint}
        energies = u.square().mean(1).tolist()
        if args.matched_budget:
            cap = sum(energies[i] for i in joint)
            reconstruction_gains = [source_gains[i] * float(x[:, coord[i]].square().mean())
                                    for i in range(len(gains))]
            choices = {'joint': joint}
            for rule in ('shared_budget', 'task_energy'):
                choices[rule] = select_budget_matched_actions(
                    gains, reconstruction_gains, energies, coord, count=len(joint), energy_cap=cap,
                    require_shared_budget=rule == 'shared_budget')
                if choices[rule] is None:
                    raise RuntimeError('matched control infeasible despite feasible joint witness')
        row_result = {'row': row, 'cooperative': pair, 'single': single, 'rules': {}}
        individual_changes = (2*(u @ r) + u.square().sum(1)) / len(r)
        row_result['pair_contains_individually_local_harmful_action'] = (
            len(pair['indices']) == 2 and any(float(individual_changes[i]) >= 0 for i in pair['indices']))
        row_result['pair_contains_source_incompatible_action'] = (
            len(pair['indices']) == 2 and any(source_gains[i] <= 0 for i in pair['indices']))
        for rule, indices in choices.items():
            response = u[indices].sum(0) if indices else torch.zeros_like(r)
            direct = float(((r+response).square()-r.square()).mean())
            row_result['rules'][rule] = {'edits': len(indices), 'local_change': direct,
                                         'task_gain': sum(gains[i] for i in indices),
                                         'energy': sum(energies[i] for i in indices),
                                         'source_incompatible_edits': sum(source_gains[i] <= 0 for i in indices)}
            for i in indices:
                col, direction = candidates[i]
                patches[rule][row, col] += direction
        if not args.matched_budget and abs(row_result['rules']['cooperative']['local_change'] - pair['local_reconstruction_change']) > 1e-8:
            raise RuntimeError('quadratic identity mismatch')
        records.append(row_result)
    # Freeze all edits before accessing validation through the model.
    from safetensors.torch import save_file
    packed = {rule: pack_weight_codes(value) for rule, value in patches.items()}
    save_file(packed, str(args.output / 'frozen_patches.safetensors'))
    (args.output / 'mechanism.json').write_text(json.dumps({'rows': records, 'frozen_at_unix': time.time()}, indent=2))
    audit = {'anchor': mean_nll(model, segments['validation'])}
    try:
        for rule, value in packed.items():
            module.qweight.copy_(value.to(module.qweight.device))
            audit[rule] = mean_nll(model, segments['validation'])
    finally:
        module.qweight.copy_(original.to(module.qweight.device))
    result = {'audit': audit, 'elapsed_seconds': time.perf_counter()-started,
              'rows_tested': len(records),
              'edits': {rule: int((value != codes).sum()) for rule, value in patches.items()},
              'scope': ('one-module matched-count/common-energy-cap diagnostic; actual energy may differ'
                        if args.matched_budget else 'one-module falsification; single control has a lower edit cap')
                       + '; no full quality or novelty claim'}
    if not args.matched_budget:
        result['pair_with_local_harmful_action'] = sum(r['pair_contains_individually_local_harmful_action'] for r in records)
        result['pair_with_source_incompatible_action'] = sum(r['pair_contains_source_incompatible_action'] for r in records)
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
