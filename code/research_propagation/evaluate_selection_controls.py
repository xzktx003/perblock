"""Evaluate a frozen set manifest on one GPU, saving every measured risk."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from research_propagation.select_counterfactual_blocks import (
    load_checkpoint, mean_nll_teacher_risk, precompute_teacher_targets,
)
from research_propagation.select_interaction_risk_blocks import substituted_blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--lane', choices=['independent', 'additive', 'certification', 'direct'], required=True)
    p.add_argument('--proposal', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if len(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')) != 1 or torch.cuda.device_count() != 1:
        raise ValueError('exactly one visible GPU required')
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    source_raw = Path(manifest['source']).read_bytes()
    if hashlib.sha256(source_raw).hexdigest() != manifest['source_sha256']:
        raise ValueError('source cache changed since manifest freeze')
    source = json.loads(source_raw)
    sets = manifest['independent_mechanism_sets'] if args.lane == 'independent' else [x['blocks'] for x in manifest['additive_controls']]
    if args.lane == 'certification':
        proposal = json.loads(args.proposal.read_text())
        if proposal['manifest_sha256'] != hashlib.sha256(raw).hexdigest():
            raise ValueError('proposal belongs to another manifest')
        sets = [proposal['proposed_blocks']]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    tokenizer = AutoTokenizer.from_pretrained(source['anchor'])
    dataset = load_dataset('wikitext', 'wikitext-2-raw-v1', split='validation')
    encoded = tokenizer('\n\n'.join(dataset['text']), return_tensors='pt', add_special_tokens=False).input_ids
    segment_indices = range(8, 32) if args.lane == 'certification' else range(8)
    segments = [encoded[:, i*2048:(i+1)*2048] for i in segment_indices]
    started = time.time()
    teacher = AutoModelForCausalLM.from_pretrained(source['teacher'], dtype=torch.bfloat16, low_cpu_mem_usage=True).to(device).eval()
    teacher.config.use_cache = False
    targets = precompute_teacher_targets(teacher, segments, device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    anchor, _ = load_checkpoint(source['anchor'], loader='transformers', dtype=torch.bfloat16, device=device, gptq_backend='torch')
    candidate, _ = load_checkpoint(source['candidate'], loader='transformers', dtype=torch.bfloat16, device=torch.device('cpu'), gptq_backend='torch')
    def evaluate():
        return mean_nll_teacher_risk(anchor, segments, targets, device, **manifest['risk'])
    base = evaluate()
    reference_key = 'certification_anchor_risk' if args.lane == 'certification' else 'screen_anchor_risk'
    if abs(base['mean_nll'] - source[reference_key]['mean_nll']) > 1e-5:
        raise ValueError('anchor replay differs from cached screen risk')
    with args.output.open('x') as f:
        header = {'type': 'protocol', 'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'lane': args.lane,
                  'anchor_risk': base, 'sets': manifest['direct_search']['budget'] if args.lane == 'direct' else len(sets), 'physical_gpu': os.environ['CUDA_VISIBLE_DEVICES'],
                  'test_metrics_used': False, 'certification_used': args.lane == 'certification'}
        f.write(json.dumps(header)+'\n')
        f.flush()
        if args.lane == 'direct':
            from research_propagation.exact_budget_search import exact_budget_search
            cache = {(int(i),): risk for i, risk in source['singleton_risks'].items()}
            cache.update({tuple(map(int, pair.split(','))):risk for pair, risk in source['pair_risks'].items()})
            physical = 0
            def oracle(blocks):
                nonlocal physical
                before = time.time()
                reused = blocks in cache
                if reused:
                    risk = cache[blocks]
                else:
                    with substituted_blocks(anchor, candidate, blocks, device):
                        risk = evaluate()
                    physical += 1
                f.write(json.dumps({'type':'measurement','blocks':list(blocks),'risk':risk,
                                    'reused':reused,'seconds':time.time()-before})+'\n')
                f.flush()
                return risk
            control = manifest['direct_search']
            result = exact_budget_search(sorted(map(int, source['singleton_risks'])), base, oracle,
                                         budget=control['budget'], width=control['width'], max_size=control['max_size'])
            result.update(type='complete', physical_queries=physical, elapsed_seconds=time.time()-started,
                          manifest_sha256=hashlib.sha256(raw).hexdigest(), test_metrics_used=False,
                          certification_used=False)
            f.write(json.dumps(result)+'\n')
            print(json.dumps({'proposed_blocks':result['proposed_blocks'], 'queries':result['queries'], 'physical':physical}))
            return
        for number, blocks in enumerate(sets, 1):
            before = time.time()
            with substituted_blocks(anchor, candidate, blocks, device):
                risk = evaluate()
            f.write(json.dumps({'type': 'measurement', 'index': number, 'blocks': blocks,
                                'risk': risk, 'seconds': time.time()-before})+'\n')
            f.flush()
        f.write(json.dumps({'type': 'complete', 'count': len(sets), 'elapsed_seconds': time.time()-started})+'\n')
    print(json.dumps({'complete': True, 'sets': len(sets), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
