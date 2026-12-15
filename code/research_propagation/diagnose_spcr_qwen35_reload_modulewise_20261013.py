"""One engineering check on an actual hybrid-attention source/anchor.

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
import sys
import time
from typing import Any


ROOT=Path(__file__).resolve().parents[2]
CODE_ROOT=ROOT/'code'
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0,str(CODE_ROOT))


def arguments() -> argparse.Namespace:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-source',type=Path,default=Path('/data01/datasets/Qwen3.5-9B'))
    parser.add_argument('--text-source',type=Path,required=True)
    parser.add_argument('--anchor',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--expected-layers',type=int,default=32)
    parser.add_argument('--expected-language-tensors',type=int,default=427)
    parser.add_argument('--seqlen',type=int,default=128)
    parser.add_argument('--linear-block',type=int,default=0)
    parser.add_argument('--full-block',type=int,default=3)
    parser.add_argument('--dtype',choices=('bfloat16','float16'),default='bfloat16')
    parser.add_argument('--logit-atol',type=float,default=1e-4)
    parser.add_argument('--logit-rtol',type=float,default=1e-5)
    parser.add_argument('--packed-logit-atol',type=float,default=.05)
    parser.add_argument('--packed-logit-rtol',type=float,default=.01)
    parser.add_argument('--packed-nll-atol',type=float,default=.02)
    parser.add_argument('--trust-remote-code',action='store_true')
    return parser.parse_args()


def anchor_fp_module_names(anchor_root: Path, block_index: int) -> frozenset[str]:
    config=json.loads((anchor_root/'config.json').read_text(encoding='utf-8'))
    quantization=config.get('quantization_config') or {}
    if (quantization.get('quant_method')!='auto-round' or int(quantization.get('bits',-1))!=3
            or int(quantization.get('group_size',-1))!=128):
        raise ValueError('Reload diagnostic requires the declared AutoRound W3A16/G128 anchor')
    prefix=f'model.layers.{int(block_index)}.'
    excluded=set()
    for name,settings in (quantization.get('extra_config') or {}).items():
        if not str(name).startswith(prefix) or not isinstance(settings,dict):
            continue
        if int(settings.get('bits',-1))==16 or settings.get('data_type')=='fp':
            excluded.add(str(name)[len(prefix):])
    return frozenset(excluded)


def persist(path:Path,payload:dict) -> None:
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temporary.replace(path)


def audit_packed_weight_roundtrip(candidate:Any,block:int,packed:dict[str,Any])->dict[str,Any]:
    """Compare wrapper QDQ weights with the exact W3 tensors encoded for reload."""
    import torch
    from research_propagation.audit_packed_qdq import _unpack_gptq

    per_module={}
    for name,module in candidate.named_modules():
        params=getattr(module,'params',None)
        if (not name or not hasattr(module,'orig_layer') or not callable(getattr(module,'_qdq_weight',None))
                or not isinstance(params,dict) or 'value' not in params):
            continue
        prefix=f'model.layers.{int(block)}.{name}'
        qweight=packed[f'{prefix}.qweight']
        qzeros=packed[f'{prefix}.qzeros']
        scales=packed[f'{prefix}.scales']
        value=params['value'].detach().clone()
        min_scale=getattr(module,'min_scale',params.get('min_scale'))
        max_scale=getattr(module,'max_scale',params.get('max_scale'))
        if min_scale is None or max_scale is None:
            raise ValueError(f'wrapper {prefix} has no min/max scale tensors')
        with torch.no_grad():
            qdq_weight,source_scale,source_zero=module._qdq_weight(
                value,min_scale.detach().clone(),max_scale.detach().clone())
        if qdq_weight is None or qdq_weight.ndim!=2:
            raise ValueError(f'wrapper {prefix} did not return a rank-2 QDQ weight')
        codes,fp32_weight,packed_zeros=_unpack_gptq(
            qweight,qzeros,scales,bits=3,group_size=128,
            shape=tuple(qdq_weight.shape),zero_point_offset=1,return_zeros=True,
        )
        expected=qdq_weight.detach().cpu().contiguous()
        out_features,in_features=expected.shape
        groups=(in_features+127)//128
        source_scale=source_scale.detach().cpu()
        if source_scale.numel()!=out_features*groups:
            raise ValueError(f'{prefix} source scale shape {tuple(source_scale.shape)} is incompatible with {(out_features,groups)}')
        source_scale=source_scale.reshape(out_features,groups)
        configured_scale_dtype=getattr(getattr(module,'orig_layer',None),'scale_dtype',None)
        packed_scale=scales.detach().cpu().contiguous()
        if tuple(packed_scale.shape)!=(groups,out_features):
            raise ValueError(f'{prefix} packed scale shape {tuple(packed_scale.shape)} is incompatible with {(groups,out_features)}')
        source_scale_expanded=source_scale.repeat_interleave(128,dim=1)[:,:in_features]
        expected_signed_codes=torch.round(expected.float()/source_scale_expanded.float()).clamp(-4,3).to(torch.int32)
        expected_codes=(expected_signed_codes+4).t().contiguous()
        group_ids=torch.div(torch.arange(in_features,dtype=torch.long),128,rounding_mode='floor')
        packed_centered_codes=(codes-packed_zeros[group_ids]).to(dtype=packed_scale.dtype)
        packed_kernel_weight=(packed_scale[group_ids]*packed_centered_codes).to(dtype=expected.dtype).t().contiguous()
        fp32_restored=fp32_weight.to(dtype=expected.dtype).contiguous()
        fp32_difference=(expected.float()-fp32_restored.float()).abs()
        kernel_difference=(expected.float()-packed_kernel_weight.float()).abs()
        code_mismatches=int((expected_codes!=codes).sum())
        expected_zero=(source_zero.detach().cpu() if isinstance(source_zero,torch.Tensor)
                       else torch.tensor(source_zero,dtype=torch.int32))
        if expected_zero.numel()==1:
            expected_zero=expected_zero.expand(groups,out_features)
        else:
            expected_zero=expected_zero.reshape(out_features,groups).t().contiguous()
        zero_equal=bool(torch.equal(packed_zeros,expected_zero.to(dtype=packed_zeros.dtype)))
        scale_equal=bool(torch.equal(source_scale.t().to(dtype=packed_scale.dtype),packed_scale))
        per_module[prefix]={
            'shape':list(expected.shape),
            'source_qdq_dtype':str(expected.dtype),
            'source_scale_dtype':str(source_scale.dtype),
            'configured_scale_dtype':str(configured_scale_dtype),
            'source_scale_dtype_matches_configuration':source_scale.dtype==configured_scale_dtype,
            'packed_scale_dtype':str(packed_scale.dtype),
            'source_scale_equal_after_pack_cast':scale_equal,
            'packed_zero_points_match_wrapper':zero_equal,
            'packed_code_mismatched_elements':code_mismatches,
            'exact_after_fp32_dequant':bool(torch.equal(expected,fp32_restored)),
            'fp32_dequant_mismatched_elements':int((expected!=fp32_restored).sum()),
            'fp32_dequant_max_abs_error':float(fp32_difference.max()),
            'fp32_dequant_mean_abs_error':float(fp32_difference.mean()),
            'exact_after_packed_scale_dtype_arithmetic':bool(torch.equal(expected,packed_kernel_weight)),
            'packed_dtype_dequant_mismatched_elements':int((expected!=packed_kernel_weight).sum()),
            'packed_dtype_dequant_max_abs_error':float(kernel_difference.max()),
            'packed_dtype_dequant_mean_abs_error':float(kernel_difference.mean()),
            'element_count':expected.numel(),
        }
    exact_count=sum(item['exact_after_packed_scale_dtype_arithmetic'] for item in per_module.values())
    exact_code_count=sum(item['packed_code_mismatched_elements']==0 for item in per_module.values())
    configured_dtype_count=sum(item['source_scale_dtype_matches_configuration'] for item in per_module.values())
    return {
        'passed':bool(per_module) and exact_count==len(per_module) and exact_code_count==len(per_module) and configured_dtype_count==len(per_module),
        'expected_module_count':len(per_module),
        'exact_module_count':exact_count,
        'exact_code_module_count':exact_code_count,
        'configured_scale_dtype_module_count':configured_dtype_count,
        'per_module':per_module,
        'comparison':'WrapperLinearV2 QDQ vs packed GPTQ codes/scales, with both fp32 dequant and stored-scale-dtype arithmetic compared after model-dtype cast',
    }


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
        import auto_round.alg_ext as auto_round_alg_ext
        alg_ext_path=Path(auto_round_alg_ext.__file__).resolve()
        payload['implementation']={
            'auto_round_alg_ext':str(alg_ext_path),
            'auto_round_alg_ext_sha256':hashlib.sha256(alg_ext_path.read_bytes()).hexdigest(),
        }
        persist(output,payload)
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
                or proof.get('language_tensor_count')!=args.expected_language_tensors):
            raise ValueError('Exact language source conversion proof missing')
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
        if (len(decoders(anchor))!=args.expected_layers
                or config.layer_types[args.linear_block]!='linear_attention'
                or config.layer_types[args.full_block]!='full_attention'):
            raise ValueError(f'Predeclared layer types do not match the actual {args.expected_layers}-layer anchor')
        started=time.monotonic()
        anchor_nll,contexts=capture_contexts_with_cotangents(anchor,inputs)
        with torch.no_grad():anchor_logits=anchor(input_ids=inputs,use_cache=False).logits.detach().cpu()
        grad_summaries={str(index):{'finite':bool(torch.isfinite(record['cotangent']).all()),'norm':float(record['cotangent'].float().norm()),'layer_type':config.layer_types[index]} for index,record in contexts.items()}
        payload['checks']['anchor_cotangents']={'passed':len(contexts)==args.expected_layers and all(item['finite'] for item in grad_summaries.values()),'anchor_nll':anchor_nll,'blocks':grad_summaries,'wall_seconds':time.monotonic()-started}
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
            weight_roundtrip=audit_packed_weight_roundtrip(candidate,block,patch)
            payload['checks'].setdefault('packed_weight_roundtrip',{})[str(block)]=weight_roundtrip
            payload['checks'][f'candidate_{block}']={'passed':True,'layer_type':config.layer_types[block],'wrapped_linears':linears,'anchor_fp_module_exclusions':sorted(excluded_fp),'optimizer_steps':1,'lr':.02,'suffix_weight':1.,'norm_matching_scale':scale,'reconstruction_before':before,'reconstruction_after':after,'suffix_linear_before':linear_before,'qdq':qdq,'suffix_whole_forward_max_abs':float((expected.float()-whole.float()).abs().max()),'packed_tensor_count':len(patch)}
            packed.update(patch)
            candidates[block]=candidate.to('cpu')
            persist(output,payload)
            del replacement,whole,expected,anchor_args,anchor_kwargs,parameters,reconstruction,suffix,gradient,candidate
            gc.collect();torch.cuda.empty_cache()
        # Evaluate both replacements simultaneously, then compare the actual
        # materialized/reloaded full checkpoint at the same exact inputs.
        anchor_layers=decoders(anchor);original_blocks={block:anchor_layers[block] for block in candidates}
        module_names_by_block={
            block:[
                name for name,module in candidate.named_modules()
                if name and hasattr(module,'orig_layer') and callable(getattr(module,'_qdq_weight',None))
            ]
            for block,candidate in candidates.items()
        }
        expected_module_outputs={}
        expected_module_handles=[]
        try:
            for block,candidate in candidates.items():anchor_layers[block]=candidate.to(device)
            expected_layer_outputs={}
            expected_handles=[]
            for block,names in module_names_by_block.items():
                layer_modules=dict(anchor_layers[block].named_modules())
                for name in names:
                    module=layer_modules[name]
                    key=f'{block}.{name}'
                    def capture_expected_module(module,args,kwargs,output,key=key):
                        expected_module_outputs[key]=_as_hidden(output).detach().float().cpu()
                    expected_module_handles.append(module.register_forward_hook(capture_expected_module,with_kwargs=True))
            for index,layer in enumerate(anchor_layers):
                def capture_expected(module,args,kwargs,output,index=index):
                    expected_layer_outputs[index]=_as_hidden(output).detach().float().cpu()
                expected_handles.append(layer.register_forward_hook(capture_expected,with_kwargs=True))
            try:
                with torch.no_grad():expected_combined=anchor(input_ids=inputs,use_cache=False).logits.detach().cpu()
            finally:
                for handle in expected_handles:handle.remove()
        finally:
            for handle in expected_module_handles:handle.remove()
            for block,original_block in original_blocks.items():anchor_layers[block]=original_block
        for candidate in candidates.values():candidate.to('cpu')
        del anchor,original_blocks,anchor_layers;gc.collect();torch.cuda.empty_cache()
        materialized=args.output_dir/'packed_model'
        payload['materialization']=materialize_patched_anchor(args.anchor,materialized,packed)
        _,reloaded=load_model_preserving_architecture(materialized,dtype=dtype,device=device,trust_remote_code=args.trust_remote_code)
        reloaded_layer_outputs={}
        reloaded_handles=[]
        reloaded_module_outputs={}
        reloaded_module_handles=[]
        missing_module_names=[]
        for block,names in module_names_by_block.items():
            layer_modules=dict(decoders(reloaded)[block].named_modules())
            for name in names:
                module=layer_modules.get(name)
                if module is None:
                    missing_module_names.append(f'{block}.{name}')
                    continue
                key=f'{block}.{name}'
                def capture_reloaded_module(module,args,kwargs,output,key=key):
                    reloaded_module_outputs[key]=_as_hidden(output).detach().float().cpu()
                reloaded_module_handles.append(module.register_forward_hook(capture_reloaded_module,with_kwargs=True))
        for index,layer in enumerate(decoders(reloaded)):
            def capture_reloaded(module,args,kwargs,output,index=index):
                reloaded_layer_outputs[index]=_as_hidden(output).detach().float().cpu()
            reloaded_handles.append(layer.register_forward_hook(capture_reloaded,with_kwargs=True))
        try:
            with torch.no_grad():actual=reloaded(input_ids=inputs,use_cache=False).logits.detach().cpu()
        finally:
            for handle in reloaded_handles:handle.remove()
            for handle in reloaded_module_handles:handle.remove()
        modulewise_errors={}
        matched_module_names=[key for key in expected_module_outputs if key in reloaded_module_outputs]
        for key in matched_module_names:
            expected_output=expected_module_outputs[key]
            reloaded_output=reloaded_module_outputs[key]
            if expected_output.shape!=reloaded_output.shape:
                modulewise_errors[key]={'shape_match':False,'expected_shape':list(expected_output.shape),'reloaded_shape':list(reloaded_output.shape)}
                continue
            difference=(expected_output-reloaded_output).abs()
            modulewise_errors[key]={
                'shape_match':True,
                'max_abs_output_error':float(difference.max()),
                'mean_abs_output_error':float(difference.mean()),
                'rms_output_error':float(torch.sqrt(torch.mean(difference.square()))),
                'output_shape':list(expected_output.shape),
            }
        first_divergent_module=next((key for key,value in modulewise_errors.items()
                                     if value.get('shape_match') and value['max_abs_output_error']>0),None)
        expected_module_names=[f'{block}.{name}' for block,names in module_names_by_block.items() for name in names]
        payload['checks']['modulewise_reload_diagnostics']={
            'first_divergent_wrapped_linear':first_divergent_module,
            'per_module':modulewise_errors,
            'missing_reloaded_modules':missing_module_names,
            'expected_module_count':len(expected_module_names),
            'matched_module_count':len(matched_module_names),
            'expected_modules_not_executed':[key for key in expected_module_names if key not in expected_module_outputs],
            'coverage_fraction':len(matched_module_names)/len(expected_module_names) if expected_module_names else 0.,
            'scope':'engineering_only; compares wrapped linear outputs before export to same named reloaded modules',
        }
        layerwise_errors={}
        for index in sorted(set(expected_layer_outputs)&set(reloaded_layer_outputs)):
            difference=(expected_layer_outputs[index]-reloaded_layer_outputs[index]).abs()
            layerwise_errors[str(index)]={
                'max_abs_hidden_error':float(difference.max()),
                'mean_abs_hidden_error':float(difference.mean()),
                'layer_type':text_config(reloaded).layer_types[index],
            }
        first_divergent_layer=next((int(index) for index,item in layerwise_errors.items() if item['max_abs_hidden_error']>0),None)
        payload['checks']['layerwise_reload_diagnostics']={
            'first_divergent_layer':first_divergent_layer,
            'per_layer':layerwise_errors,
            'scope':'engineering_only; hidden-state trace between in-memory candidates and materialized/reloaded checkpoint',
        }
        expected_nll=float(next_token_nll(expected_combined,inputs.cpu()));actual_nll=float(next_token_nll(actual,inputs.cpu()))
        expected_float=expected_combined.float()
        actual_float=actual.float()
        absolute=(actual_float-expected_float).abs()
        flattened=absolute.reshape(-1)
        # Quantile over all token-vocabulary cells can exceed torch's sorting
        # kernel limits for large vocabularies.  Estimate the global error
        # distribution with a reproducible, uniform sample from each token
        # position; retain exact reductions for mean, RMS, and maximum below.
        error_matrix=absolute.reshape(-1,absolute.shape[-1])
        samples_per_position=min(4096,error_matrix.shape[1])
        sample_generator=torch.Generator(device='cpu').manual_seed(42)
        sample_indices=torch.randint(error_matrix.shape[1],(error_matrix.shape[0],samples_per_position),generator=sample_generator)
        sampled_errors=error_matrix.gather(1,sample_indices).reshape(-1)
        quantiles=torch.quantile(sampled_errors,torch.tensor([0.5,0.9,0.95,0.99,0.999],dtype=sampled_errors.dtype))
        expected_top1=expected_float.argmax(dim=-1)
        actual_top1=actual_float.argmax(dim=-1)
        top1_equal=(expected_top1==actual_top1)
        expected_top5=expected_float.topk(5,dim=-1).indices
        actual_top5=actual_float.topk(5,dim=-1).indices
        top5_overlap=(expected_top5.unsqueeze(-1)==actual_top5.unsqueeze(-2)).any(dim=-1).float().sum(dim=-1).mean()
        vocab_size=expected_float.shape[-1]
        worst_flat_index=int(flattened.argmax())
        worst_position=worst_flat_index//vocab_size
        worst_vocab_index=worst_flat_index%vocab_size
        position_mean=absolute.reshape(-1,vocab_size).mean(dim=-1)
        worst_positions=position_mean.topk(min(5,position_mean.numel())).indices
        close=torch.allclose(expected_float,actual_float,atol=args.packed_logit_atol,rtol=args.packed_logit_rtol)
        nll_close=abs(actual_nll-expected_nll)<=args.packed_nll_atol
        payload['checks']['whole_packed_export_reload']={'passed':bool(close and nll_close),'max_abs_logit_error':float(flattened.max()),'candidate_nll':expected_nll,'reloaded_nll':actual_nll,'absolute_nll_error':abs(actual_nll-expected_nll),'engineering_tolerances_only':True}
        payload['checks']['logit_error_diagnostics']={
            'absolute_error_quantiles':{key:float(value) for key,value in zip(('p50','p90','p95','p99','p99_9'),quantiles)},
            'quantile_sampling':{'method':'uniform vocabulary sample per token position','seed':42,'samples_per_position':samples_per_position,'total_samples':int(sampled_errors.numel())},
            'mean_absolute_logit_error':float(flattened.mean()),
            'rms_logit_error':float(torch.sqrt(torch.mean(flattened.square()))),
            'token_positions':int(expected_top1.numel()),
            'top1_match_count':int(top1_equal.sum()),
            'top1_match_rate':float(top1_equal.float().mean()),
            'mean_top5_overlap_count':float(top5_overlap),
            'worst_error':{'position':int(worst_position),'vocab_index':int(worst_vocab_index),'expected_logit':float(expected_float.reshape(-1)[worst_flat_index]),'reloaded_logit':float(actual_float.reshape(-1)[worst_flat_index])},
            'highest_mean_error_positions':[{'position':int(index),'mean_abs_logit_error':float(position_mean[index])} for index in worst_positions],
            'gate_tolerances':{'atol':args.packed_logit_atol,'rtol':args.packed_logit_rtol,'nll_atol':args.packed_nll_atol},
            'diagnostic_only':True,
        }
        payload['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
        persist(output,payload)
        payload.update(status='diagnostic_complete',production_gate_passed=bool(close and nll_close),finished_at=datetime.now(timezone.utc).isoformat(),production2048_quality_evaluated=False)
        persist(output,payload)
        from report_spcr_qwen35_reload_modulewise_20261013 import write_report
        payload['report']=str(write_report(output,args.output_dir.parent.name))
        persist(output,payload)
    except Exception as error:
        payload.update(status='failed',error_type=type(error).__name__,error=str(error),finished_at=datetime.now(timezone.utc).isoformat())
        persist(output,payload)
        try:
            from report_spcr_qwen35_reload_modulewise_20261013 import write_report
            payload['report']=str(write_report(output,args.output_dir.parent.name))
            persist(output,payload)
        except Exception as report_error:
            payload['report_generation_error']=f'{type(report_error).__name__}: {report_error}'
            persist(output,payload)
        raise
    print(json.dumps({'output':str(output),'status':payload['status'],'report':payload.get('report'),'engineering_only':True},ensure_ascii=False))


if __name__=='__main__':main()
