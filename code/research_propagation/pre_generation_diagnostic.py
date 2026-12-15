"""Candidate-free block diagnostic using first-order loss response.

Uses only an existing quantized anchor, its floating-point source, and calibration
text. The hypothetical FP block correction is not a trainable/quantized candidate
and its Taylor response is NOT a guarantee of achievable repair benefit.

The signed Taylor score is a direction-sensitive exploratory proxy.  The repair
upper bound is deliberately direction agnostic: it is a recall-oriented screen
before the trained-candidate risk gate decides whether an intervention helps.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F


def hidden(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError('unsupported decoder output')


def rank_k_capture_ratio(correction, rank=16, oversample=8, device=None):
    """Estimate the correction's rank-k energy using a fixed-seed range sketch.

    This measures activation-space compressibility only; it is not a certificate
    that a legal quantized weight update can realize the correction.
    """
    if rank <= 0 or oversample < 0:
        raise ValueError('rank must be positive and oversample non-negative')
    matrix = correction.detach().float().reshape(-1, correction.shape[-1])
    if device is not None:
        matrix = matrix.to(device)
    total = matrix.square().sum()
    if float(total) == 0.0:
        return 0.0
    sketch_width = min(rank + oversample, min(matrix.shape))
    if sketch_width <= 0:
        return 0.0
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(42)
    omega = torch.randn((matrix.shape[1], sketch_width), generator=generator,
                        device=matrix.device, dtype=matrix.dtype)
    basis, _ = torch.linalg.qr(matrix @ omega, mode='reduced')
    sketch = basis.transpose(0, 1) @ matrix
    captured = torch.linalg.svdvals(sketch)[:rank].square().sum()
    return float((captured / total).clamp_(0, 1))


def correction_statistics(correction, gradient, rank_device=None):
    if correction.shape != gradient.shape:
        raise ValueError('correction/gradient shape mismatch')
    delta, grad = correction.detach().float(), gradient.detach().float()
    if not torch.isfinite(delta).all() or not torch.isfinite(grad).all():
        raise ValueError('nonfinite diagnostic')
    correction_squared_norm = float(delta.square().sum())
    gradient_squared_norm = float(grad.square().sum())
    return dict(predicted_nll_improvement=float(-(delta*grad).sum()),
                local_error_mse=float(delta.square().mean()),
                correction_squared_norm=correction_squared_norm,
                gradient_squared_norm=gradient_squared_norm,
                repair_upper_bound=(correction_squared_norm * gradient_squared_norm) ** .5,
                rank16_capture_ratio=rank_k_capture_ratio(correction, device=rank_device))


def mean_repair_upper_bounds(records):
    """Return per-block mean Cauchy bounds, including legacy diagnostic files."""
    if not records or not records[0].get('blocks'):
        raise ValueError('diagnostic records are empty')
    depth = len(records[0]['blocks'])
    scores = []
    for block in range(depth):
        values = []
        for record in records:
            row = record['blocks'][block]
            if row.get('block') != block:
                raise ValueError('diagnostic block order mismatch')
            value = row.get('repair_upper_bound')
            if value is None:
                value = (row['correction_squared_norm'] * row['gradient_squared_norm']) ** .5
            values.append(float(value))
        scores.append(sum(values) / len(values))
    return scores


def diagnose_segment(anchor, reference, input_ids):
    """One anchor forward/backward plus one reference pass per block, no updates."""
    device = input_ids.device
    rows, handles = {}, []
    for model in (anchor, reference):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    if len(anchor.model.layers) != len(reference.model.layers):
        raise ValueError('decoder depth mismatch')

    def hook_for(index):
        def hook(_module, args, kwargs, output):
            h = hidden(output)
            # Frozen weights otherwise leave the first block output outside
            # autograd. No parameter gradients or optimizer are introduced.
            if not h.requires_grad:
                h.requires_grad_(True)
            fp_block = reference.model.layers[index]
            try:
                fp_block.to(device)
                with torch.no_grad():
                    fp_output = hidden(fp_block(*args, **kwargs))
                    delta = (fp_output.float()-h.detach().float()).cpu()
            finally:
                fp_block.to('cpu')
            def backward(gradient):
                rows[index] = correction_statistics(delta, gradient.detach().cpu(), rank_device=device)
                return gradient
            h.register_hook(backward)
        return hook

    try:
        for i, layer in enumerate(anchor.model.layers):
            handles.append(layer.register_forward_hook(hook_for(i), with_kwargs=True))
        logits = anchor(input_ids=input_ids, use_cache=False).logits
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                               input_ids[:, 1:].reshape(-1))
        loss.backward()
        if len(rows) != len(anchor.model.layers):
            raise RuntimeError('missing block gradients; diagnostic invalid')
        return float(loss.detach()), [dict(block=i, **rows[i]) for i in sorted(rows)]
    finally:
        for handle in handles:
            handle.remove()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True)
    p.add_argument('--anchor', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--segments', type=int, default=4)
    p.add_argument('--seqlen', type=int, default=2048)
    p.add_argument('--selected-count', type=int, default=12)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.segments, args.seqlen-1, args.selected_count) <= 0:
        raise ValueError('positive sample/count arguments required')
    if torch.cuda.device_count()!=1 or len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))!=1:
        raise ValueError('one visible GPU required')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    from research_propagation.select_counterfactual_blocks import load_checkpoint
    started = time.perf_counter()
    device = torch.device('cuda:0')
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    # Training text only. No validation/test scores or pre-trained candidate input.
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
    reference = AutoModelForCausalLM.from_pretrained(args.source, dtype=torch.bfloat16,
                                                    low_cpu_mem_usage=True).eval()
    anchor, _ = load_checkpoint(args.anchor, loader='transformers', dtype=torch.bfloat16,
                                device=device, gptq_backend='torch')
    if anchor.config.model_type != reference.config.model_type or reference.config.model_type not in ('qwen3','llama'):
        raise ValueError('only same-family Qwen3/Llama source and anchor supported')
    if args.selected_count > len(anchor.model.layers):
        raise ValueError('selected-count exceeds depth')
    torch.cuda.reset_peak_memory_stats()
    records = []
    for i in range(args.segments):
        segment = ids[:, i*args.seqlen:(i+1)*args.seqlen]
        if segment.shape[1] != args.seqlen:
            raise ValueError('insufficient calibration text')
        loss, blocks = diagnose_segment(anchor, reference, segment.to(device))
        records.append(dict(segment=i, input_sha256=hashlib.sha256(segment.numpy().tobytes()).hexdigest(),
                            nll=loss, blocks=blocks))
        gc.collect()
    summary = []
    statistic_keys = ('predicted_nll_improvement','local_error_mse',
                      'correction_squared_norm','gradient_squared_norm','repair_upper_bound',
                      'rank16_capture_ratio')
    for i in range(len(anchor.model.layers)):
        summary.append(dict(block=i, **{key: sum(r['blocks'][i][key] for r in records)/len(records)
                        for key in statistic_keys},
                        qir_score=sum(max(0.0, r['blocks'][i]['predicted_nll_improvement']) *
                                      r['blocks'][i]['rank16_capture_ratio'] for r in records)/len(records)))
    ranking = sorted(summary, key=lambda r: (-r['qir_score'], r['block']))
    qir_selected = sorted(r['block'] for r in ranking[:args.selected_count])
    signed_ranking = sorted(summary, key=lambda r: (-r['predicted_nll_improvement'], r['block']))
    selected = sorted(r['block'] for r in signed_ranking[:args.selected_count] if r['predicted_nll_improvement']>0)
    simple = sorted(r['block'] for r in sorted(summary,key=lambda r:(-r['local_error_mse'],r['block']))[:len(selected)])
    upper_bound = sorted(r['block'] for r in sorted(
        summary,key=lambda r:(-r['repair_upper_bound'],r['block']))[:len(selected)])
    torch.cuda.synchronize()
    result = dict(source=args.source, anchor=args.anchor, candidate_input=None,
                  dataset='wikitext-2-raw-v1:train', seqlen=args.seqlen, segments=args.segments,
                  selected_count_cap=args.selected_count, selected_blocks=selected,
                  qir_selected_blocks=qir_selected, qir_rank=16, qir_sketch_oversample=8,
                  qir_score='mean(max(0, predicted_nll_improvement) * rank16_capture_ratio)',
                  local_mse_control_blocks=simple, repair_upper_bound_blocks=upper_bound,
                  physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'], elapsed_seconds=time.perf_counter()-started,
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), records=records, summary=summary,
                  interpretation='FP local correction Taylor signal only, not achieved W3 improvement; no trained candidate or task score accessed')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k:result[k] for k in ('selected_blocks','qir_selected_blocks','local_mse_control_blocks',
                                            'repair_upper_bound_blocks','elapsed_seconds')}))


if __name__ == '__main__':
    main()
