"""Materialize only frozen acquired layers; audit without fallback/selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from safetensors.torch import load_file, save_file

from research_propagation.anchor_code_repair import unpack_weight_codes, pack_weight_codes
from research_propagation.run_anchor_code_repair import mean_nll
from research_propagation.select_counterfactual_blocks import load_checkpoint


def interaction_residuals(results, baseline_nll):
    residuals = {}
    for rule, item in results.items():
        if rule.startswith('single_'):
            continue
        additive = sum(results[f'single_{b}']['audit']['mean_nll']-baseline_nll for b in item['layers'])
        actual = item['audit']['mean_nll']-baseline_nll
        residuals[rule] = {'sum_single_nll_changes':additive,
                           'joint_nll_change':actual, 'nonadditive_residual':actual-additive}
    return residuals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--singletons', action='store_true', help='Diagnose frozen union one layer at a time, not selection.')
    p.add_argument('--extra-selections', type=Path, help='Train-only frozen additional six-layer rules.')
    p.add_argument('--audit-offset', type=int, default=88)
    p.add_argument('--audit-split', choices=('train','validation'), default='validation')
    p.add_argument('--audit-segments', type=int, default=8)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.audit_offset < 0 or args.audit_segments < 1:
        raise ValueError('nonnegative audit offset and positive segment count required')
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
        raise ValueError('one visible GPU required')
    summary = json.loads((args.probe/'summary.json').read_text())
    selected = dict(summary['selected_layers'])
    selected['uniform_depth'] = [0,7,14,21,28,35]
    if args.extra_selections:
        extras = json.loads(args.extra_selections.read_text())
        if set(extras)&set(selected):
            raise ValueError('extra selection cannot overwrite a control')
        selected.update(extras)
    if any(len(set(v)) != 6 for v in selected.values()):
        raise ValueError('six unique acquired layers required')
    if args.singletons:
        selected.update({f'single_{b}':[b] for b in sorted({b for group in selected.values() for b in group})})
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    protocol = {'probe': str(args.probe), 'selected_layers': selected,
                'audit_split': args.audit_split,
                'audit_segments': list(range(args.audit_offset,args.audit_offset+args.audit_segments)), 'seqlen': 2048,
                'no_audit_selection_or_fallback': True, 'frozen_at_unix': time.time(),
                'probe_summary_sha256': hashlib.sha256((args.probe/'summary.json').read_bytes()).hexdigest(),
                'bank_sha256': hashlib.sha256((args.probe/'sparse_action_coordinates.safetensors').read_bytes()).hexdigest(),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.extra_selections:
        protocol['extra_selection_file']=str(args.extra_selections)
        protocol['extra_selection_sha256']=hashlib.sha256(args.extra_selections.read_bytes()).hexdigest()
    if args.audit_split == 'validation':
        protocol['audit_validation_segments'] = protocol['audit_segments']
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2))
    from transformers import AutoTokenizer
    from datasets import load_dataset
    anchor = summary['protocol']['anchor']
    tokenizer = AutoTokenizer.from_pretrained(anchor)
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split=args.audit_split)
    ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
    segments = [ids[:,i*2048:(i+1)*2048] for i in protocol['audit_segments']]
    if any(s.shape[1] != 2048 for s in segments):
        raise ValueError('insufficient audit data')
    (args.output/'data_hashes.json').write_text(json.dumps([hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in segments]))
    model, _ = load_checkpoint(anchor, loader='transformers', dtype=torch.bfloat16,
                              device=torch.device('cuda:0'), gptq_backend='torch')
    bank = load_file(str(args.probe/'sparse_action_coordinates.safetensors'))
    union = {b for group in selected.values() for b in group}
    modules = {n:m for n,m in model.named_modules() if hasattr(m,'qweight') and n.startswith('model.layers.') and int(n.split('.')[2]) in union}
    originals = {n:m.qweight.cpu().clone() for n,m in modules.items()}
    patches, counts = {}, {}
    for name, module in modules.items():
        codes = unpack_weight_codes(originals[name])
        if not torch.equal(pack_weight_codes(codes), originals[name]):
            raise RuntimeError('zero-edit mismatch')
        indices = bank[name+'.indices'].long()
        directions = bank[name+'.directions'].long()
        if indices.unique().numel() != indices.numel() or not ((directions == 1)|(directions == -1)).all():
            raise ValueError('invalid sparse actions')
        edited = codes.flatten().clone()
        edited[indices] += directions
        if not ((edited >= 0)&(edited <= 7)).all():
            raise ValueError('illegal packed codes')
        patches[name] = pack_weight_codes(edited.reshape(codes.shape))
        counts[name] = len(indices)
    # Save only the union required by the three frozen controls, never all layers.
    for rule, group in selected.items():
        if rule.startswith('single_'):
            continue  # diagnostic singletons do not need duplicate saved patches
        save_file({n+'.qweight':p for n,p in patches.items() if int(n.split('.')[2]) in group}, str(args.output/(rule+'_patch.safetensors')))
        (args.output/(rule+'_selection.json')).write_text(json.dumps({'accepted_blocks':group,
            'meaning':'pre-acquired on train scores, not accepted after audit', 'frozen_at_unix':time.time()}))
    materialization_seconds = time.perf_counter()-started
    baseline = mean_nll(model, segments)
    results = {}
    try:
        for rule, group in selected.items():
            for name, module in modules.items():
                value = patches[name] if int(name.split('.')[2]) in group else originals[name]
                module.qweight.copy_(value.to(module.qweight.device))
            results[rule] = {'layers':group, 'edited_codes':sum(c for n,c in counts.items() if int(n.split('.')[2]) in group),
                             'audit':mean_nll(model, segments)}
    finally:
        for name, module in modules.items():
            module.qweight.copy_(originals[name].to(module.qweight.device))
    result = {'baseline':baseline, 'results':results, 'probe_seconds':summary['elapsed_seconds'],
              'loading_materialization_seconds':materialization_seconds,
              'elapsed_seconds':time.perf_counter()-started, 'unique_blocks_materialized_for_all_controls':len(union),
              'scope':f'frozen acquisition diagnostic on {args.audit_split}; no full quality claim'}
    if args.singletons:
        base = baseline['mean_nll']
        result['interaction_residuals'] = interaction_residuals(results, base)
    (args.output/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
