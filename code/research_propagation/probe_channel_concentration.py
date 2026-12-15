"""Read-only train-input diagnostics for the post-selected channel hypothesis."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch


def channel_moments(x):
    x = x.detach().reshape(-1, x.shape[-1]).float()
    energy = x.square()
    mean = x.mean(0)
    second = energy.mean(0)
    return {'token_count': x.shape[0], 'first_token': x[0].cpu().tolist(),
            'mean': mean.cpu().tolist(), 'second_moment': second.cpu().tolist(),
            'mean_fraction': (mean.square() / second.clamp_min(1e-30)).cpu().tolist(),
            'max_abs': x.abs().amax(0).cpu().tolist(),
            'peak_token_energy_fraction': (energy.amax(0) / energy.sum(0).clamp_min(1e-30)).cpu().tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--anchor', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count() != 1:
        raise ValueError('exactly one visible GPU required')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    protocol = {'anchor': args.anchor, 'train_segments': [0, 1, 2, 3],
                'seqlen': 2048, 'layers': [0, 7, 14, 21, 28, 35],
                'postselected_channel': 396, 'model_mutations': 0,
                'scope': 'descriptive diagnostic, not independent causal evidence',
                'gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                'started_at_unix': time.time(),
                'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(min(16 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 1))
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from research_propagation.select_counterfactual_blocks import load_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(args.anchor)
    data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    ids = tokenizer('\n\n'.join(data['text']), return_tensors='pt', add_special_tokens=False).input_ids
    model, _ = load_checkpoint(args.anchor, loader='transformers', dtype=torch.bfloat16,
                               device=torch.device('cuda:0'), gptq_backend='torch')
    model.eval()
    records, handles, hashes = [], [], []
    segment = 0
    for layer in protocol['layers']:
        name = f'model.layers.{layer}.self_attn.q_proj'
        def hook(module, inp, layer=layer):
            records.append({'layer': layer, 'segment': segment, **channel_moments(inp[0])})
        handles.append(model.get_submodule(name).register_forward_pre_hook(hook))
    try:
        with torch.inference_mode():
            for segment in protocol['train_segments']:
                seq = ids[:, segment*2048:(segment+1)*2048]
                if seq.shape[1] != 2048:
                    raise ValueError('incomplete calibration sequence')
                hashes.append(hashlib.sha256(seq.numpy().tobytes()).hexdigest())
                model(input_ids=seq.to('cuda:0'), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    result = {'protocol': protocol, 'records': records, 'data_hashes': hashes,
              'elapsed_seconds': time.perf_counter()-started}
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'records': len(records), 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
