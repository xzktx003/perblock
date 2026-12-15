"""Measure the omitted deployment-anchor to RTN entry displacement.

This is a falsification diagnostic, not a new acquisition method or certificate.
Only train text is read; disposable RTN blocks receive no optimizer updates.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from research_propagation.pre_generation_diagnostic import hidden
from research_propagation.probe_exact_reachable_candidates import (
    capture_anchor_cotangents, configure_w3_linears, tree_detach_to,
)


def displacement_accounting(anchor, initial, endpoint, gradient):
    """Exact algebraic decomposition within a fixed first-order output model."""
    if not (anchor.shape == initial.shape == endpoint.shape == gradient.shape):
        raise ValueError("all displacement tensors must have the same shape")
    a, q0, qt, g = [x.detach().float() for x in (anchor, initial, endpoint, gradient)]
    if not all(torch.isfinite(x).all() for x in (a, q0, qt, g)):
        raise ValueError("nonfinite displacement tensor")
    entry = float(((q0 - a) * g).sum())
    training = float(((qt - q0) * g).sum())
    total = float(((qt - a) * g).sum())
    return {"entry_predicted_nll_change": entry,
            "training_predicted_nll_change": training,
            "total_predicted_nll_change": total,
            "entry_output_mse": float((q0 - a).square().mean())}


def nll(model, ids):
    logits = model(input_ids=ids, use_cache=False).logits
    return float(F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                 ids[:, 1:].reshape(-1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--anchor', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--segments', type=int, default=4)
    p.add_argument('--segment-offset', type=int, default=0)
    p.add_argument('--exact-blocks', type=int, nargs='+', default=[0, 7, 14, 21, 28, 35])
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.segments < 1 or args.segment_offset < 0:
        raise ValueError('invalid segment range')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible or torch.cuda.device_count() != 1:
        raise ValueError('exactly one GPU required')
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from auto_round.alg_ext import wrapper_block_v2
    from research_propagation.select_counterfactual_blocks import load_checkpoint

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt',
                    add_special_tokens=False).input_ids
    device = torch.device('cuda:0')
    source = AutoModelForCausalLM.from_pretrained(args.source, dtype=torch.bfloat16,
                                                low_cpu_mem_usage=True).eval()
    anchor, _ = load_checkpoint(args.anchor, loader='transformers',
                                dtype=torch.bfloat16, device=device, gptq_backend='torch')
    depth = len(anchor.model.layers)
    if len(source.model.layers) != depth or any(i < 0 or i >= depth for i in args.exact_blocks):
        raise ValueError('incompatible decoder depth or exact block indices')
    torch.cuda.reset_peak_memory_stats()
    records = []
    for i in range(args.segment_offset, args.segment_offset + args.segments):
        segment = ids[:, i * 2048:(i + 1) * 2048].to(device)
        if segment.shape[1] != 2048:
            raise ValueError('insufficient train tokens')
        anchor_nll, contexts = capture_anchor_cotangents(anchor, segment)
        rows = []
        for l in range(depth):
            block = deepcopy(source.model.layers[l]).to(device).eval()
            for parameter in block.parameters():
                parameter.requires_grad_(False)
            context = contexts[l]
            block_args = tree_detach_to(context['args'], device)
            kwargs = tree_detach_to(context['kwargs'], device)
            with torch.no_grad():
                fp = hidden(block(*block_args, **kwargs)).float()
            configure_w3_linears(block, bits=3, group_size=128)
            wrapper_block_v2(block, enable_minmax_tuning=True,
                             enable_norm_bias_tuning=False, enable_torch_compile=False, device=device)
            with torch.no_grad():
                q0 = hidden(block(*block_args, **kwargs)).float()
                a = context['anchor_output'].to(device)
                g = context['gradient'].to(device)
                row = {'block': l, **displacement_accounting(a, q0, q0, g),
                       'fp_repair_predicted_nll_change': float(((fp - a.float()) * g.float()).sum())}
                if l in args.exact_blocks:
                    original = anchor.model.layers[l]
                    try:
                        anchor.model.layers[l] = block
                        row['entry_actual_nll_change'] = nll(anchor, segment) - anchor_nll
                    finally:
                        anchor.model.layers[l] = original
            rows.append(row)
            del block, fp, q0, a, g, block_args, kwargs
            gc.collect()
        records.append({'segment': i, 'anchor_nll': anchor_nll,
                        'input_sha256': hashlib.sha256(segment.cpu().numpy().tobytes()).hexdigest(),
                        'blocks': rows})
        del contexts
    summary = []
    for l in range(depth):
        keys = [k for k in records[0]['blocks'][l] if k != 'block']
        summary.append({'block': l, **{k: sum(r['blocks'][l][k] for r in records) / len(records)
                                        for k in keys}})
    result = {'method': 'anchor-entry-displacement-falsification', 'source': args.source,
              'anchor': args.anchor, 'dataset': 'wikitext-2-raw-v1:train', 'seqlen': 2048,
              'segments': args.segments, 'segment_offset': args.segment_offset,
              'exact_blocks': args.exact_blocks, 'optimizer_updates_executed': 0,
              'model_checkpoint_written': False, 'records': records, 'summary': summary,
              'physical_gpu': visible, 'elapsed_seconds': time.perf_counter() - started,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'interpretation': 'Entry cost is measured. It does not prove a trained candidate will be harmful, '
                                'nor certify that an anchor-preserving alternative will improve quality.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'elapsed_seconds': result['elapsed_seconds'],
                      'exact_block_results': [r for r in summary if 'entry_actual_nll_change' in r]}, indent=2))


if __name__ == '__main__':
    main()
