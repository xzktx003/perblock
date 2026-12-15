"""Audit frozen packed models across text windows and nested certification sizes."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from research_propagation.certify_finite_resolution_risk import resolution_gate


def aggregate_risks(rows):
    if not rows:
        raise ValueError('empty risk window')
    tokens = sum(int(r['tokens']) for r in rows)
    confident = sum(int(r['confident_tokens']) for r in rows)
    if tokens <= 0 or confident <= 0:
        raise ValueError('nonpositive risk denominator')
    flips = sum(int(r['confident_flips']) for r in rows)
    return dict(tokens=tokens, confident_tokens=confident, confident_flips=flips,
                mean_nll=sum(r['mean_nll'] * r['tokens'] for r in rows) / tokens,
                mean_margin_violation=sum(r['mean_margin_violation'] * r['tokens'] for r in rows) / tokens,
                confident_flip_rate=flips / confident)


def summarize(measurements, manifest):
    rows = {}
    for item in measurements:
        key = (item['model'], item['window'], item['segment'])
        if key in rows:
            raise ValueError('duplicate segment measurement')
        rows[key] = item['risk']
    summaries = []
    for model, spec in manifest['models'].items():
        if 'anchor' not in spec:
            continue
        for window in manifest['windows']:
            for size in manifest['sample_sizes']:
                anchor = aggregate_risks([rows[(spec['anchor'], window['id'], i)] for i in range(size)])
                proposed = aggregate_risks([rows[(model, window['id'], i)] for i in range(size)])
                gate = resolution_gate(anchor, proposed, confidence_delta=0.05,
                                       margin_cap=manifest['risk']['margin_cap'], min_nll_improvement=1e-5)
                strict = (gate['deltas']['nll_improvement'] >= 1e-5 and
                          gate['deltas']['mean_margin_violation'] <= 0 and
                          gate['deltas']['confident_flip_rate'] <= 0)
                summaries.append(dict(model=model, window=window['id'], segments=size,
                                      anchor_risk=anchor, proposal_risk=proposed,
                                      finite_resolution_gate=gate, strict_accepted=strict))
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    import torch
    from datasets import Dataset, load_dataset
    from transformers import AutoTokenizer
    from research_propagation.select_counterfactual_blocks import (
        load_checkpoint, mean_nll_teacher_risk, precompute_teacher_targets,
    )
    if torch.cuda.device_count() != 1 or len(os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')) != 1:
        raise ValueError('exactly one visible GPU required')
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    for path, expected in manifest['frozen_artifact_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'frozen artifact changed: {path}')
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    tokenizer = AutoTokenizer.from_pretrained(manifest['teacher'])
    wiki = load_dataset('wikitext', 'wikitext-2-raw-v1', split='validation')
    corpora = {'wiki': '\n\n'.join(wiki['text'])}
    c4 = Dataset.from_file(manifest['c4_arrow'])
    max_c4 = max(w['offset'] + 24 for w in manifest['windows'] if w['corpus'] == 'c4')
    documents, chars = [], 0
    for item in c4:
        documents.append(str(item['text']))
        chars += len(documents[-1]) + 2
        if chars >= max_c4 * 2048 * 12:
            break
    corpora['c4'] = '\n\n'.join(documents)
    encoded = {key: tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids
               for key, text in corpora.items()}
    segments, identities = [], []
    for window in manifest['windows']:
        for i in range(24):
            offset = window['offset'] + i
            segment = encoded[window['corpus']][:, offset*2048:(offset+1)*2048]
            if segment.shape[1] != 2048:
                raise ValueError(f'incomplete window: {window}')
            segments.append(segment)
            identities.append(dict(window=window['id'], segment=i, corpus_segment=offset,
                                   input_sha256=hashlib.sha256(segment.numpy().tobytes()).hexdigest()))
    args.output_dir.mkdir(parents=True)
    device = torch.device('cuda:0')
    started = time.time()
    teacher, _ = load_checkpoint(manifest['teacher'], loader='transformers', dtype=torch.bfloat16,
                                device=device, gptq_backend='torch')
    targets = precompute_teacher_targets(teacher, segments, device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    measurements = []
    with (args.output_dir / 'segment_risks.jsonl').open('x') as f:
        f.write(json.dumps(dict(type='protocol', manifest_sha256=hashlib.sha256(raw).hexdigest(),
                                physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                                audit_only=True, proposal_selection_performed=False))+'\n')
        f.flush()
        for name, spec in manifest['models'].items():
            model, _ = load_checkpoint(spec['path'], loader='transformers', dtype=torch.bfloat16,
                                       device=device, gptq_backend='torch')
            for segment, target, identity in zip(segments, targets, identities, strict=True):
                risk = mean_nll_teacher_risk(model, [segment], [target], device, **manifest['risk'])
                row = dict(type='measurement', model=name, **identity, risk=risk)
                measurements.append(row)
                f.write(json.dumps(row)+'\n')
                f.flush()
            del model
            gc.collect()
            torch.cuda.empty_cache()
        summary = dict(audit_only=True, elapsed_seconds=time.time()-started,
                       manifest_sha256=hashlib.sha256(raw).hexdigest(),
                       results=summarize(measurements, manifest))
        with (args.output_dir / 'summary.json').open('x') as out:
            json.dump(summary, out, indent=2)
            out.write('\n')
        f.write(json.dumps(dict(type='complete', measurements=len(measurements),
                                elapsed_seconds=time.time()-started))+'\n')


if __name__ == '__main__':
    main()
