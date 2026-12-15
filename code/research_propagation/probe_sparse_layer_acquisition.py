"""Source-free all-layer pre-generation probe of fixed sparse code directions.

First train segment proposes directions; three other train segments score them.
No candidate block or model checkpoint is materialized. Scores are first-order
empirical diagnostics, not lower bounds on held-out improvement.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from research_propagation.anchor_code_repair import unpack_weight_codes
from research_propagation.select_counterfactual_blocks import load_checkpoint


def rank_layers(records, budget):
    if not records or not 0 < budget <= len(records):
        raise ValueError('invalid acquisition budget')
    if any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in records.values()):
        raise ValueError('three finite scoring gains required per layer')
    return {
        'mean_gain': sorted(records, key=lambda b: (-sum(records[b])/3, b))[:budget],
        'minimum_gain': sorted(records, key=lambda b: (-min(records[b]), b))[:budget],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
        raise ValueError('one visible GPU required')
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    torch.set_num_threads(4)
    protocol = {'anchor': args.anchor, 'proposal_train_segment': 0,
                'score_train_segments': [1, 2, 3], 'seqlen': 2048,
                'code_fraction_per_module': .0001, 'acquire_layers': 6,
                'no_candidate_checkpoints': True, 'source_model_loaded': False,
                'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                'frozen_at_unix': time.time(),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2))
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
    seq = [ids[:,i*2048:(i+1)*2048] for i in range(4)]
    if any(s.shape[1] != 2048 for s in seq):
        raise ValueError('insufficient train text')
    (args.output/'data_hashes.json').write_text(json.dumps([
        hashlib.sha256(s.numpy().tobytes()).hexdigest() for s in seq], indent=2))
    model, _ = load_checkpoint(args.anchor, loader='transformers', dtype=torch.bfloat16,
                              device=torch.device('cuda:0'), gptq_backend='torch')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {n:m for n,m in model.named_modules() if n.startswith('model.layers.') and hasattr(m, 'qweight')}
    for module in modules.values():
        if module.bits != 3 or module.group_size != 128:
            raise ValueError('W3/G128 required')
        if hasattr(module, 'g_idx') and not torch.equal(module.g_idx.cpu().long(), torch.arange(module.infeatures)//128):
            raise ValueError('unsupported group mapping')
    bank, scores, handles = {}, {}, []
    segment = 0
    torch.cuda.reset_peak_memory_stats()

    def hook_for(name):
        def hook(module, inp, output):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            if not output.requires_grad:
                output.requires_grad_(True)
            def backward(gradient):
                g = gradient.detach().reshape(-1, gradient.shape[-1]).float().t() @ x
                h = x.square().mean(0)
                if segment == 0:
                    codes = unpack_weight_codes(module.qweight.detach().cpu()).to(g.device)
                    step = module.scales.detach().float().t().repeat_interleave(128, 1)
                    direction = torch.where(g*step < 0, 1, -1)
                    gain = -(g*step*direction)
                    legal = (codes+direction >= 0) & (codes+direction <= 7) & (gain > 0)
                    energy = step.square()*h.reshape(1,-1)
                    density = torch.where(legal, gain/energy.clamp_min(1e-30), -torch.inf)
                    count = max(1, math.floor(codes.numel()*.0001))
                    indices = torch.argsort(density.flatten(), descending=True, stable=True)[:count]
                    indices = indices[legal.flatten()[indices]]
                    bank[name] = {'indices': indices.cpu(),
                                  'directions': direction.flatten()[indices].to(torch.int8).cpu(),
                                  'deltas': (step*direction).flatten()[indices].cpu(),
                                  'input_width': codes.shape[1]}
                    scores[name] = []
                action = bank[name]
                index = action['indices'].to(g.device)
                delta = action['deltas'].to(g.device)
                scores[name].append({'segment': segment,
                                     'task_gain': float((-g.flatten()[index]*delta).double().sum()),
                                     'response_diagonal_energy': float((delta.square()*h[index % action['input_width']]).double().sum())})
                return gradient
            output.register_hook(backward)
        return hook
    try:
        for name, module in modules.items():
            handles.append(module.register_forward_hook(hook_for(name)))
        for segment, s in enumerate(seq):
            s = s.to('cuda:0')
            logits = model(input_ids=s, use_cache=False).logits
            loss = F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]), s[:,1:].reshape(-1))
            loss.backward()
            del logits, loss
    finally:
        for handle in handles:
            handle.remove()
    layers = sorted({int(n.split('.')[2]) for n in modules})
    layer_scores = {b:[sum(scores[n][s]['task_gain'] for n in modules if int(n.split('.')[2]) == b)
                      for s in (1,2,3)] for b in layers}
    chosen = rank_layers(layer_scores, 6)
    # Only sparse coordinates, not dense quantized blocks. Allows later exact
    # materialization of chosen layers without repeating gradient selection.
    from safetensors.torch import save_file
    save_file({n+'.'+key:value for n, row in bank.items() for key,value in row.items() if isinstance(value, torch.Tensor)},
              str(args.output/'sparse_action_coordinates.safetensors'))
    result = {'protocol': protocol, 'layer_scores': layer_scores, 'selected_layers': chosen,
              'module_scores': scores, 'elapsed_seconds': time.perf_counter()-started,
              'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
              'sparse_action_count': sum(len(v['indices']) for v in bank.values()),
              'candidate_blocks_materialized': 0,
              'scope': 'generation-free scoring, unverified ranking; not a new theory or quality result'}
    (args.output/'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('module_scores','protocol')}, indent=2))


if __name__ == '__main__':
    main()
