"""Evaluate frozen budget-prefix proposals without retaining checkpoints."""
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
from datasets import load_dataset
from transformers import AutoTokenizer
from research_propagation.select_counterfactual_blocks import load_checkpoint, mean_nll_teacher_risk, precompute_teacher_targets
from research_propagation.select_interaction_risk_blocks import substituted_blocks
from research_propagation.certify_finite_resolution_risk import resolution_gate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if torch.cuda.device_count()!=1 or len(os.environ.get('CUDA_VISIBLE_DEVICES','').split(','))!=1:
        raise ValueError('exactly one visible GPU required')
    manifest=json.loads(args.manifest.read_text())
    for path,sha in manifest['frozen_artifact_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
            raise ValueError(f'changed source: {path}')
    if args.output.exists():
        raise FileExistsError(args.output)
    source=json.loads(Path(manifest['source']).read_text())
    tokenizer=AutoTokenizer.from_pretrained(source['teacher'])
    encoded={}
    for split in ('validation','test'):
        data=load_dataset('wikitext','wikitext-2-raw-v1',split=split)
        encoded[split]=tokenizer('\n\n'.join(data['text']),return_tensors='pt',add_special_tokens=False).input_ids
    cert=[encoded['validation'][:,i*2048:(i+1)*2048] for i in range(8,32)]
    test=[encoded['test'][:,i*2048:(i+1)*2048] for i in range(encoded['test'].shape[1]//2048)]
    device=torch.device('cuda:0')
    started=time.time()
    teacher,_=load_checkpoint(source['teacher'],loader='transformers',dtype=torch.bfloat16,device=device,gptq_backend='torch')
    targets=precompute_teacher_targets(teacher,cert,device)
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    anchor,_=load_checkpoint(source['anchor'],loader='transformers',dtype=torch.bfloat16,device=device,gptq_backend='torch')
    candidate,_=load_checkpoint(source['candidate'],loader='transformers',dtype=torch.bfloat16,device=torch.device('cpu'),gptq_backend='torch')
    baseline=mean_nll_teacher_risk(anchor,cert,targets,device,**manifest['risk'])
    if abs(baseline['mean_nll']-source['certification_anchor_risk']['mean_nll'])>1e-5:
        raise ValueError('certification anchor replay mismatch')
    cert_cache={():baseline}
    test_cache={}
    with args.output.open('x') as f:
        f.write(json.dumps(dict(type='protocol',manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                                inference_form='in-memory complete block substitutions, no new checkpoint',
                                anchor_risk=baseline,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES']))+'\n')
        f.flush()
        for point in manifest['points']:
            blocks=tuple(point['blocks'])
            if blocks not in cert_cache:
                with substituted_blocks(anchor,candidate,blocks,device):
                    cert_cache[blocks]=mean_nll_teacher_risk(anchor,cert,targets,device,**manifest['risk'])
            gate=resolution_gate(baseline,cert_cache[blocks],confidence_delta=.05,margin_cap=4.,min_nll_improvement=1e-5)
            accepted=blocks if gate['accepted'] else ()
            if accepted not in test_cache:
                losses=[]
                with substituted_blocks(anchor,candidate,accepted,device), torch.inference_mode():
                    for i,segment in enumerate(test):
                        inputs=segment.to(device)
                        logits=anchor(input_ids=inputs,use_cache=False).logits.float()
                        labels=inputs[:,1:].contiguous()
                        nll=F.cross_entropy(logits[:,:-1].contiguous().view(-1,logits.shape[-1]),labels.view(-1),reduction='sum')
                        losses.append(dict(segment=i,nll_sum=float(nll),tokens=labels.numel(),
                                           input_sha256=hashlib.sha256(segment.numpy().tobytes()).hexdigest()))
                        del inputs,logits,labels,nll
                mean=sum(r['nll_sum'] for r in losses)/sum(r['tokens'] for r in losses)
                test_cache[accepted]=dict(mean_nll=mean,perplexity=math.exp(mean),segment_results=losses)
            row=dict(type='point',**point,gate=gate,accepted_blocks=list(accepted),
                     screen_token_evaluations=(point['action_queries']+1)*8*2047,
                     certification_token_evaluations=2*24*2047,test=test_cache[accepted])
            f.write(json.dumps(row)+'\n')
            f.flush()
        f.write(json.dumps(dict(type='complete',points=len(manifest['points']),
                                unique_certification_proposals=len(cert_cache)-1,
                                unique_test_models=len(test_cache),elapsed_seconds=time.time()-started))+'\n')


if __name__=='__main__':
    main()
