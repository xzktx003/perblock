"""Train-only terminal Gauss-Newton sketch of frozen sparse layer actions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from research_propagation.anchor_code_repair import unpack_weight_codes, pack_weight_codes
from research_propagation.compose_gptq_blocks import _unpack_zero_codes
from research_propagation.select_counterfactual_blocks import load_checkpoint
from research_propagation.terminal_fisher_sketch import fisher_cotangent, sketch_gram, cross_residual, next_conditional_layer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--probe',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--projection-offset',type=int,default=0)
    p.add_argument('--projections',type=int,default=8)
    p.add_argument('--conditional-steps',type=int,default=0,
                   help='Sequentially acquire/apply one layer per refreshed diagonal sketch; default static probe.')
    p.add_argument('--extra-selections',type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.projection_offset < 0 or args.projections < 1:
        raise ValueError('nonnegative projection offset and positive projection count required')
    if args.conditional_steps < 0 or (args.conditional_steps and args.extra_selections):
        raise ValueError('nonnegative conditional steps; extra frozen sets are for static diagnostics only')
    if not os.environ.get('CUDA_VISIBLE_DEVICES') or torch.cuda.device_count()!=1:
        raise ValueError('one visible GPU required')
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    torch.set_num_threads(4)
    previous = json.loads((args.probe/'summary.json').read_text())
    anchor = previous['protocol']['anchor']
    protocol = {'anchor':anchor,'action_probe':str(args.probe),'train_segment':1,'seqlen':2048,
        'projections':args.projections,'projection_offset':args.projection_offset,'projection_rng_seed':0,'physical_gpu':os.environ['CUDA_VISIBLE_DEVICES'],
        'scope':'fixed seed defines estimator only; no seed ablation; train-only diagnostic',
        'conditional_steps':args.conditional_steps,
        'backward_passes':max(1,args.conditional_steps)*(args.projections+1),
        'code_sha256':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                       for n in ('probe_terminal_fisher.py','terminal_fisher_sketch.py')},
        'bank_sha256':hashlib.sha256((args.probe/'sparse_action_coordinates.safetensors').read_bytes()).hexdigest(),
        'frozen_at_unix':time.time()}
    if args.extra_selections:
        protocol['extra_selections_sha256']=hashlib.sha256(args.extra_selections.read_bytes()).hexdigest()
        protocol['extra_selections']=json.loads(args.extra_selections.read_text())
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tokenizer = AutoTokenizer.from_pretrained(anchor)
    data = load_dataset('wikitext','wikitext-2-raw-v1',split='train')
    ids = tokenizer('\n\n'.join(data['text']),return_tensors='pt',add_special_tokens=False).input_ids[:,2048:4096]
    if ids.shape[1]!=2048:
        raise ValueError('insufficient data')
    (args.output/'data_hash.json').write_text(json.dumps({'sha256':hashlib.sha256(ids.numpy().tobytes()).hexdigest()}))
    model,_ = load_checkpoint(anchor,loader='transformers',dtype=torch.bfloat16,
                             device=torch.device('cuda:0'),gptq_backend='torch')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = {n:m for n,m in model.named_modules() if hasattr(m,'qweight') and n.startswith('model.layers.')}
    bank = load_file(str(args.probe/'sparse_action_coordinates.safetensors'))
    directions = {}
    for name,module in modules.items():
        if type(module).__module__ != 'auto_round_extension.torch.qlinear_torch_zp' or module.bits!=3 or module.group_size!=128:
            raise ValueError('only explicit +1 zero W3/G128 supported')
        if hasattr(module,'g_idx') and not torch.equal(module.g_idx.cpu().long(),torch.arange(module.infeatures)//128):
            raise ValueError('unsupported group mapping')
        index = bank[name+'.indices'].long()
        d = bank[name+'.directions'].long()
        codes = unpack_weight_codes(module.qweight.cpu())
        rows,cols = index//module.infeatures,index%module.infeatures
        zeros = _unpack_zero_codes(module.qzeros.cpu(),bits=3,out_features=module.outfeatures).t()+1
        s = module.scales.cpu().t()[rows,cols//128]
        c,z = codes.flatten()[index],zeros[rows,cols//128]
        old = (s*(c-z)).to(torch.bfloat16).float()
        new = (s*(c+d-z)).to(torch.bfloat16).float()
        directions[name] = torch.sparse_coo_tensor(torch.stack([rows,cols]).to('cuda:0'),
            (new-old).to('cuda:0'),size=(module.outfeatures,module.infeatures)).coalesce()
    depth = len(model.model.layers)
    if args.conditional_steps > depth:
        raise ValueError('conditional budget exceeds model depth')
    records = torch.zeros((args.projections+1,depth),dtype=torch.float64)
    current = 0
    handles = []
    def hook_for(name):
        def hook(module,inp,output):
            x = inp[0].detach().reshape(-1,inp[0].shape[-1])
            if not output.requires_grad:
                output.requires_grad_(True)
            def backward(gradient):
                # Actual dequantized code displacement at fixed anchor input.
                response = torch.sparse.mm(directions[name],x.float().t()).t()
                value = (gradient.detach().reshape_as(response).float()*response).double().sum()
                records[current,int(name.split('.')[2])] += float(value)
                return gradient
            output.register_hook(backward)
        return hook
    torch.cuda.reset_peak_memory_stats()
    preparation_seconds = time.perf_counter()-start
    selected, stages, originals = [], [], {}
    edited_codes = 0
    try:
        for n,m in modules.items():
            handles.append(m.register_forward_hook(hook_for(n)))
        ids = ids.to('cuda:0')
        generator = torch.Generator(device='cuda:0').manual_seed(0)
        for stage in range(max(1,args.conditional_steps)):
            stage_start = time.perf_counter()
            records.zero_()
            current = 0
            z = model(input_ids=ids,use_cache=False).logits[:,:-1].float().reshape(2047,-1)
            loss = F.cross_entropy(z,ids[:,1:].reshape(-1))
            loss.backward(retain_graph=True)
            probabilities = z.detach().softmax(-1)
            if stage == 0:
                for _ in range(args.projection_offset):
                    unused = torch.randn(probabilities.shape,device='cuda:0',generator=generator)
                    del unused
            for current in range(1,args.projections+1):
                noise = torch.randn(probabilities.shape,device='cuda:0',generator=generator)
                u = fisher_cotangent(probabilities,noise)
                (z*u).sum().backward(retain_graph=current<args.projections)
                del noise,u
            if args.conditional_steps:
                k = sketch_gram(records[1:])
                chosen = next_conditional_layer(records[0],k,selected)
                stages.append({'stage':stage,'selected_before':list(selected),'selected_layer':chosen,
                    'train_nll_before':float(loss.detach()),'linear':records[0].tolist(),
                    'gram_diagonal':k.diag().tolist(),'features':records[1:].tolist(),
                    'predicted_next_nll_change':float(records[0,chosen]+.5*k[chosen,chosen])})
                for name,module in modules.items():
                    if int(name.split('.')[2]) != chosen:
                        continue
                    originals[name] = module.qweight.detach().cpu().clone()
                    codes = unpack_weight_codes(originals[name])
                    index = bank[name+'.indices'].long()
                    move = bank[name+'.directions'].long()
                    if index.unique().numel()!=index.numel() or not ((move==1)|(move==-1)).all():
                        raise ValueError('invalid sparse code actions')
                    flat = codes.flatten().clone()
                    flat[index] += move
                    if not ((flat >= 0)&(flat <= 7)).all():
                        raise ValueError('illegal conditional code action')
                    module.qweight.copy_(pack_weight_codes(flat.reshape(codes.shape)).to(module.qweight.device))
                    edited_codes += len(index)
                selected.append(chosen)
                stages[-1]['elapsed_seconds'] = time.perf_counter()-stage_start
            del z,loss,probabilities
        if args.conditional_steps:
            save_file({n+'.qweight':modules[n].qweight.detach().cpu().contiguous() for n in originals},
                      str(args.output/'conditional_diagonal_patch.safetensors'))
            (args.output/'selection.json').write_text(json.dumps({'conditional_diagonal':selected},indent=2))
            (args.output/'conditional_diagonal_selection.json').write_text(json.dumps({
                'accepted_blocks':selected,'meaning':'train-only sequential acquisition, no audit acceptance',
                'frozen_at_unix':time.time()},indent=2))
    finally:
        for h in handles:
            h.remove()
        for name,value in originals.items():
            modules[name].qweight.copy_(value.to(modules[name].qweight.device))
    if args.conditional_steps:
        result = {'protocol':protocol,'selected_layers':selected,'stages':stages,
                  'edited_codes':edited_codes,'candidate_blocks_materialized':len(selected),
                  'preparation_seconds':preparation_seconds,'elapsed_seconds':time.perf_counter()-start,
                  'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
                  'scope':'conditional diagonal acquisition hypothesis; no held-out quality or novelty guarantee'}
        (args.output/'summary.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','stages')},indent=2))
        return
    gram = sketch_gram(records[1:])
    groups = dict(previous['selected_layers'])
    groups['uniform_depth'] = [0,7,14,21,28,35]
    if args.extra_selections:
        if set(protocol['extra_selections'])&set(groups):
            raise ValueError('extra selections overwrite controls')
        groups.update(protocol['extra_selections'])
    predictions = {}
    for name,group in groups.items():
        first = float(records[0,group].sum())
        quadratic = .5*float(gram[group][:,group].sum())
        predictions[name] = {'linear_nll_change':first,'gauss_newton_quadratic':quadratic,
            'predicted_total_change':first+quadratic,'predicted_nonadditive_residual':cross_residual(gram,group)}
    result = {'protocol':protocol,'features':records[1:].tolist(),'task_directional_derivatives':records[0].tolist(),
        'gram':gram.tolist(),'predictions':predictions,'preparation_seconds':preparation_seconds,
        'elapsed_seconds':time.perf_counter()-start,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'scope':f'{args.projections}-projection single-train-segment GGN estimate; no full-Hessian or finite-step certificate'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('gram','features','protocol','task_directional_derivatives')},indent=2))


if __name__=='__main__':
    main()
