"""Apply the same frozen one-direction empirical gate to all four pilot lanes."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from research_propagation.select_counterfactual_blocks import (
    load_checkpoint,
    mean_nll_teacher_risk,
    precompute_teacher_targets,
    select_blocks_pareto,
)
from research_propagation.certify_finite_resolution_risk import (
    finite_sample_screen_tolerances,
    resolution_gate,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gate-mode', choices=('strict', 'finite_resolution'), default='strict')
    parser.add_argument('--confidence-delta', type=float, default=0.05,
                        help='Family-wise risk confidence delta; divided over screen/held-out stages and lanes in finite_resolution mode.')
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if torch.cuda.device_count()!=1:
        raise ValueError('one visible GPU required')
    pilot = json.loads((args.pilot/'manifest.json').read_text())
    risk = dict(temperature=.65,margin_cap=4.,fragile_threshold=1.,clip_margin_violation=True)
    lane_count = len(pilot['lanes'])
    if lane_count <= 0:
        raise ValueError('pilot must contain at least one candidate lane')
    if not 0.0 < args.confidence_delta < 1.0:
        raise ValueError('--confidence-delta must lie in (0, 1)')
    stage_delta = args.confidence_delta / (2 * lane_count) if args.gate_mode == 'finite_resolution' else args.confidence_delta
    args.output_dir.mkdir(parents=True)
    protocol = dict(pilot=str(args.pilot.resolve()), pilot_manifest_sha256=hashlib.sha256((args.pilot/'manifest.json').read_bytes()).hexdigest(),
                    risk=risk, screen_segments=8, heldout_segments=24, direction='conditional_forward',
                    heldout_rule='sample-size-aware paired Hoeffding resolution; bounded empirical heuristic, not an absolute non-regression guarantee',
                    proposals_per_lane=1, gate_mode=args.gate_mode,
                    family_confidence_delta=args.confidence_delta, per_stage_delta=stage_delta,
                    familywise_allocation='union bound across screen and held-out stages and all candidate lanes',
                    physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),frozen_at_unix=time.time())
    (args.output_dir/'manifest.json').write_text(json.dumps(protocol,indent=2)+'\n')
    device = torch.device('cuda:0')
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(pilot['source'])
    corpus = load_dataset('wikitext','wikitext-2-raw-v1',split='validation')
    ids = tok('\n\n'.join(corpus['text']),return_tensors='pt',add_special_tokens=False).input_ids
    segments = [ids[:,i*2048:(i+1)*2048] for i in range(32)]
    teacher = AutoModelForCausalLM.from_pretrained(pilot['source'],dtype=torch.bfloat16,low_cpu_mem_usage=True).to(device).eval()
    targets = precompute_teacher_targets(teacher,segments,device)
    del teacher
    gc.collect(); torch.cuda.empty_cache()
    common_seconds = time.perf_counter()-start
    for name, blocks in pilot['lanes'].items():
        started = time.perf_counter()
        anchor,_ = load_checkpoint(pilot['anchor'],loader='transformers',dtype=torch.bfloat16,device=device,gptq_backend='torch')
        candidate_path = args.pilot/name/'combined'
        candidate,_ = load_checkpoint(str(candidate_path),loader='transformers',dtype=torch.bfloat16,device=torch.device('cpu'),gptq_backend='torch')
        baseline = mean_nll_teacher_risk(anchor,segments[8:],targets[8:],device,**risk)
        screen_margin_tolerance = 0.0
        screen_flip_tolerance = 0
        screen_tolerance_record = {'mode': 'strict_zero_tolerance'}
        if args.gate_mode == 'finite_resolution':
            screen_baseline = mean_nll_teacher_risk(anchor,segments[:8],targets[:8],device,**risk)
            screen_tolerance_record = finite_sample_screen_tolerances(
                screen_baseline, confidence_delta=stage_delta, margin_cap=risk['margin_cap'])
            screen_margin_tolerance = float(screen_tolerance_record['max_margin_violation_regression'])
            screen_flip_tolerance = int(screen_tolerance_record['max_confident_flip_increase'])
        # Mutates anchor to accepted screen subset, never reads heldout outcomes during search.
        selected = select_blocks_pareto(anchor,candidate,segments[:8],targets[:8],device=device,
                     min_nll_improvement=1e-5,selection_mode='conditional_forward',
                     max_margin_violation_regression=screen_margin_tolerance,
                     max_confident_flip_increase=screen_flip_tolerance,
                     candidate_block_indices=blocks,**risk)
        frozen = dict(anchor=pilot['anchor'],candidate=str(candidate_path.resolve()),
                      candidate_blocks=list(blocks),
                      screen_accepted_blocks=selected['accepted_blocks'],
                      proposed_blocks=selected['accepted_blocks'],screen=selected,
                      screen_tolerance=screen_tolerance_record,
                      frozen_at_unix=time.time())
        (args.output_dir/f'{name}_frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
        proposed = mean_nll_teacher_risk(anchor,segments[8:],targets[8:],device,**risk)
        gate = resolution_gate(baseline,proposed,confidence_delta=stage_delta,margin_cap=4.,min_nll_improvement=1e-5)
        torch.cuda.synchronize()
        result = dict(**frozen,accepted_blocks=selected['accepted_blocks'] if gate['accepted'] else [],
                      anchor_risk=baseline,proposal_risk=proposed,gate=gate,
                      risk_semantics=risk, interpretation='bounded empirical heuristic; family-wise screen/held-out resolution allocation; not an absolute non-regression guarantee',
                      lane_seconds_including_load=time.perf_counter()-started,
                      shared_teacher_seconds_to_charge_each_lane=common_seconds,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
        (args.output_dir/f'{name}_selection.json').write_text(json.dumps(result,indent=2)+'\n')
        del anchor,candidate
        gc.collect(); torch.cuda.empty_cache()
    print(json.dumps({name:json.loads((args.output_dir/f'{name}_selection.json').read_text())['accepted_blocks'] for name in pilot['lanes']}))


if __name__=='__main__':
    main()
