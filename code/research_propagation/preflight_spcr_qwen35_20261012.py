"""One engineering check on actual Qwen3.5 source/anchor, before production runs.

This is a cache-free, short-sequence integration check, not paper accuracy or
calibration evidence. It covers source conversion, all boundary gradients,
mixed suffix replay and real wrapped/packed candidates for both layer types.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime,timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any


ROOT=Path(__file__).resolve().parents[2]


def arguments() -> argparse.Namespace:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-source',type=Path,default=Path('/data01/datasets/Qwen3.5-9B'))
    parser.add_argument('--text-source',type=Path,required=True)
    parser.add_argument('--anchor',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--seqlen',type=int,default=128)
    parser.add_argument('--linear-block',type=int,default=0)
    parser.add_argument('--full-block',type=int,default=3)
    parser.add_argument('--dtype',choices=('bfloat16','float16'),default='bfloat16')
    parser.add_argument('--logit-atol',type=float,default=1e-4)
    parser.add_argument('--logit-rtol',type=float,default=1e-5)
    parser.add_argument('--packed-logit-atol',type=float,default=.05)
    parser.add_argument('--packed-logit-rtol',type=float,default=.01)
    parser.add_argument('--packed-nll-atol',type=float,default=.02)
    parser.add_argument('--expected-layers',type=int,default=32)
    parser.add_argument('--expected-language-tensors',type=int,default=427)
    parser.add_argument('--trust-remote-code',action='store_true')
    return parser.parse_args()


def persist(path:Path,payload:dict) -> None:
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def anchor_fp_module_names(anchor_root: Path, block_index: int) -> frozenset[str]:
    config = json.loads((anchor_root / 'config.json').read_text(encoding='utf-8'))
    quantization = config.get('quantization_config') or {}
    if (
        quantization.get('quant_method') != 'auto-round'
        or int(quantization.get('bits', -1)) != 3
        or int(quantization.get('group_size', -1)) != 128
    ):
        raise ValueError('Qwen3.5 preflight requires the declared AutoRound W3A16/G128 anchor')
    prefix = f'model.layers.{int(block_index)}.'
    extra = quantization.get('extra_config') or {}
    excluded = set()
    for name, settings in extra.items():
        if not str(name).startswith(prefix) or not isinstance(settings, dict):
            continue
        if int(settings.get('bits', -1)) == 16 or settings.get('data_type') == 'fp':
            excluded.add(str(name)[len(prefix):])
    return frozenset(excluded)


def main() -> None:
    args=arguments()
    args.output_dir=args.output_dir.resolve()
    if not args.output_dir.is_relative_to((ROOT/'code').resolve()):raise ValueError('Preflight outputs must live under code/')
    if args.output_dir.exists():raise FileExistsError(args.output_dir)
    if args.seqlen<8:raise ValueError('Need at least eight input tokens')
    args.output_dir.mkdir(parents=True)
    output=args.output_dir/'preflight.json'
    payload={'scope':'engineering_only; actual full pretrained/quantized checkpoints, shortened input; not paper evidence',
             'status':'running','started_at':datetime.now(timezone.utc).isoformat(),
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'config':{key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()},'checks':{}}
    persist(output,payload)
    import torch
    try:
        from research_propagation.spcr_qwen35_adapter_20261012 import decoders,text_config,load_model_preserving_architecture,replay_suffix,capture_contexts_with_cotangents
        from research_propagation.probe_tcap_suffix_counterfactual import (
            capture_layer_contexts,next_token_nll,_as_hidden,tree_detach_to,_average_linear_imatrix,_attach_imatrix,
            configure_w3_linears,trainable_quantizer_entries,average_reconstruction_gradients,
            average_suffix_linear_gradients,project_wrapped_block_qdq,mean_reconstruction_loss,
        )
        from research_propagation.tcap_synth_export import pack_wrapped_block_tensors,materialize_patched_anchor
        from auto_round.alg_ext import wrapper_block_v2
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
        if visible not in {str(index) for index in range(8)} or torch.cuda.device_count()!=1:
            raise ValueError('Allocate exactly one physical GPU0–7 via CUDA_VISIBLE_DEVICES')
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)
        device=torch.device('cuda:0');dtype=getattr(torch,args.dtype)
        payload['environment']={'physical_gpu':visible,'gpu_name':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda}
        torch.cuda.reset_peak_memory_stats()
        proof=json.loads((args.text_source/'language_scope_manifest.json').read_text(encoding='utf-8'))
        if (proof.get('all_retained_tensor_bytes_equal') is not True
                or proof.get('language_tensor_count') != args.expected_language_tensors):
            raise ValueError('Exact language source conversion proof missing or has unexpected tensor count')
        payload['conversion_manifest_sha256']=hashlib.sha256((args.text_source/'language_scope_manifest.json').read_bytes()).hexdigest()
        started=time.monotonic()
        tokenizer,model=load_model_preserving_architecture(args.full_source,dtype=dtype,device=device,trust_remote_code=args.trust_remote_code)
        text='The language model predicts the next token from all preceding tokens. This deterministic input checks a hybrid quantized decoder. '
        ids=tokenizer(text,add_special_tokens=False)['input_ids']
        ids=(ids*((args.seqlen+len(ids)-1)//len(ids)))[:args.seqlen]
        inputs=torch.tensor([ids],dtype=torch.long,device=device)
        payload['input_ids_sha256']=hashlib.sha256(inputs.cpu().numpy().tobytes()).hexdigest()
        with torch.no_grad():full_logits=model(input_ids=inputs,use_cache=False).logits.detach().cpu()
        del model;gc.collect();torch.cuda.empty_cache()
        _,source=load_model_preserving_architecture(args.text_source,dtype=dtype,device=device,trust_remote_code=args.trust_remote_code)
        for parameter in source.parameters():parameter.requires_grad_(False)
        with torch.no_grad():clean_logits=source(input_ids=inputs,use_cache=False).logits.detach().cpu()
        equal=torch.allclose(full_logits.float(),clean_logits.float(),atol=args.logit_atol,rtol=args.logit_rtol)
        payload['checks']['full_source_clean_text_logits']={'passed':bool(equal),'max_abs_error':float((full_logits.float()-clean_logits.float()).abs().max()),'full_nll':float(next_token_nll(full_logits,inputs.cpu())),'text_nll':float(next_token_nll(clean_logits,inputs.cpu())),'wall_seconds':time.monotonic()-started}
        persist(output,payload)
        if not equal:raise RuntimeError('Full source/clean-text logits equivalence failed')
        del full_logits,clean_logits
        _,source_contexts=capture_layer_contexts(source,inputs)
        source.to('cpu');gc.collect();torch.cuda.empty_cache()
        _,anchor=load_model_preserving_architecture(args.anchor,dtype=dtype,device=device,trust_remote_code=args.trust_remote_code)
        for parameter in anchor.parameters():parameter.requires_grad_(False)
        config=text_config(anchor)
        if (len(decoders(anchor)) != args.expected_layers
                or config.layer_types[args.linear_block] != 'linear_attention'
                or config.layer_types[args.full_block] != 'full_attention'):
            raise ValueError('Predeclared layer types do not match the configured hybrid anchor')
        started=time.monotonic()
        anchor_nll,contexts=capture_contexts_with_cotangents(anchor,inputs)
        with torch.no_grad():anchor_logits=anchor(input_ids=inputs,use_cache=False).logits.detach().cpu()
        grad_summaries={str(index):{'finite':bool(torch.isfinite(record['cotangent']).all()),'norm':float(record['cotangent'].float().norm()),'layer_type':config.layer_types[index]} for index,record in contexts.items()}
        payload['checks']['anchor_cotangents']={
            'passed':(
                len(contexts)==args.expected_layers
                and len(grad_summaries)==args.expected_layers
                and all(item['finite'] for item in grad_summaries.values())
            ),
            'anchor_nll':anchor_nll,'blocks':grad_summaries,'wall_seconds':time.monotonic()-started,
        }
        persist(output,payload)
        if not payload['checks']['anchor_cotangents']['passed']:raise RuntimeError('Actual anchor backward/cotangents failed')
        candidates={};packed={}
        for block in (args.linear_block,args.full_block):
            original=contexts[block]['output'].to(device)
            replayed=replay_suffix(anchor,block_index=block,replacement_hidden=original,contexts=contexts).detach().cpu()
            replay_equal=torch.allclose(anchor_logits.float(),replayed.float(),atol=args.logit_atol,rtol=args.logit_rtol)
            payload['checks'][f'unmodified_suffix_{block}']={'passed':bool(replay_equal),'max_abs_error':float((anchor_logits.float()-replayed.float()).abs().max()),'layer_type':config.layer_types[block]}
            persist(output,payload)
            if not replay_equal:raise RuntimeError(f'Per-layer unmodified suffix does not reproduce full anchor at{block}')
            del original,replayed
            torch.manual_seed(42+block);torch.cuda.manual_seed_all(42+block)
            candidate=deepcopy(decoders(source)[block]).to(device).eval()
            for parameter in candidate.parameters():parameter.requires_grad_(False)
            records=[source_contexts[block]]
            _attach_imatrix(candidate,_average_linear_imatrix(candidate,records,device=device))
            excluded_fp=anchor_fp_module_names(args.anchor,block)
            missing_exclusions=excluded_fp.difference(dict(candidate.named_modules()))
            if missing_exclusions:
                raise ValueError(f'anchor FP modules are absent from source block {block}: {sorted(missing_exclusions)}')
            linears=configure_w3_linears(candidate,bits=3,group_size=128,exclude_module_names=excluded_fp)
            wrapper_block_v2(candidate,enable_minmax_tuning=True,enable_norm_bias_tuning=False,enable_torch_compile=False,device=device)
            entries=trainable_quantizer_entries(candidate);parameters=tuple(entry[2] for entry in entries)
            reconstruction,before=average_reconstruction_gradients(candidate,records,parameters,device=device)
            suffix,linear_before=average_suffix_linear_gradients(candidate,[contexts[block]],parameters,device=device)
            primary_norm=math.sqrt(sum(float(grad.float().square().sum()) for grad in reconstruction if grad is not None))
            suffix_norm=math.sqrt(sum(float(grad.float().square().sum()) for grad in suffix if grad is not None))
            scale=primary_norm/suffix_norm if suffix_norm>1e-20 else 0.
            with torch.no_grad():
                for parameter,r,c in zip(parameters,reconstruction,suffix):
                    gradient=(torch.zeros_like(parameter) if r is None else r)+(torch.zeros_like(parameter) if c is None else c)*scale
                    parameter.add_(gradient.sign(),alpha=-.02)
            qdq=project_wrapped_block_qdq(candidate,ratio=.10,sample_count=4096,grid_steps=16)
            after=mean_reconstruction_loss(candidate,records,device=device)
            anchor_args=tree_detach_to(contexts[block]['args'],device);anchor_kwargs=tree_detach_to(contexts[block]['kwargs'],device)
            with torch.no_grad():replacement=_as_hidden(candidate(*anchor_args,**anchor_kwargs)).detach()
            expected=replay_suffix(anchor,block_index=block,replacement_hidden=replacement,contexts=contexts).detach().cpu()
            def replace_hidden(module,args,kwargs,output):return replacement
            handle=decoders(anchor)[block].register_forward_hook(replace_hidden,with_kwargs=True)
            try:
                with torch.no_grad():whole=anchor(input_ids=inputs,use_cache=False).logits.detach().cpu()
            finally:handle.remove()
            exact=torch.allclose(expected.float(),whole.float(),atol=args.logit_atol,rtol=args.logit_rtol)
            patch=pack_wrapped_block_tensors(candidate,block)
            if not exact or not patch:raise RuntimeError(f'Candidate suffix/full-forward/pack failed at{block}')
            payload['checks'][f'candidate_{block}']={'passed':True,'layer_type':config.layer_types[block],'wrapped_linears':linears,'anchor_fp_module_exclusions':sorted(excluded_fp),'optimizer_steps':1,'lr':.02,'suffix_weight':1.,'norm_matching_scale':scale,'reconstruction_before':before,'reconstruction_after':after,'suffix_linear_before':linear_before,'qdq':qdq,'suffix_whole_forward_max_abs':float((expected.float()-whole.float()).abs().max()),'packed_tensor_count':len(patch)}
            packed.update(patch)
            candidates[block]=candidate.to('cpu')
            persist(output,payload)
            del replacement,whole,expected,anchor_args,anchor_kwargs,parameters,reconstruction,suffix,gradient,candidate
            gc.collect();torch.cuda.empty_cache()
        # Evaluate both replacements simultaneously, then compare the actual
        # materialized/reloaded full checkpoint at the same exact inputs.
        anchor_layers=decoders(anchor);original_blocks={block:anchor_layers[block] for block in candidates}
        try:
            for block,candidate in candidates.items():anchor_layers[block]=candidate.to(device)
            with torch.no_grad():expected_combined=anchor(input_ids=inputs,use_cache=False).logits.detach().cpu()
        finally:
            for block,original_block in original_blocks.items():anchor_layers[block]=original_block
        for candidate in candidates.values():candidate.to('cpu')
        del anchor,original_blocks,anchor_layers;gc.collect();torch.cuda.empty_cache()
        materialized=args.output_dir/'packed_model'
        payload['materialization']=materialize_patched_anchor(args.anchor,materialized,packed)
        _,reloaded=load_model_preserving_architecture(materialized,dtype=dtype,device=device,trust_remote_code=args.trust_remote_code)
        with torch.no_grad():actual=reloaded(input_ids=inputs,use_cache=False).logits.detach().cpu()
        expected_nll=float(next_token_nll(expected_combined,inputs.cpu()));actual_nll=float(next_token_nll(actual,inputs.cpu()))
        close=torch.allclose(expected_combined.float(),actual.float(),atol=args.packed_logit_atol,rtol=args.packed_logit_rtol)
        nll_close=abs(actual_nll-expected_nll)<=args.packed_nll_atol
        payload['checks']['whole_packed_export_reload']={'passed':bool(close and nll_close),'max_abs_logit_error':float((actual.float()-expected_combined.float()).abs().max()),'candidate_nll':expected_nll,'reloaded_nll':actual_nll,'absolute_nll_error':abs(actual_nll-expected_nll),'engineering_tolerances_only':True}
        payload['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        persist(output,payload)
        if not close or not nll_close:raise RuntimeError('Materialized full-model export/reload exceeds declared tolerances')
        payload.update(status='passed',finished_at=datetime.now(timezone.utc).isoformat(),production2048_quality_evaluated=False)
        persist(output,payload)
    except Exception as error:
        payload.update(status='failed',error_type=type(error).__name__,error=str(error),finished_at=datetime.now(timezone.utc).isoformat())
        persist(output,payload)
        raise
    print(json.dumps({'output':str(output),'status':payload['status'],'engineering_only':True},ensure_ascii=False))


if __name__=='__main__':main()
