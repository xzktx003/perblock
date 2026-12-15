"""CPU-only optimistic relaxation, not a deployable selector or quality claim."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
from scipy.optimize import linprog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', type=Path, required=True)
    p.add_argument('--nll', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    t = load_file(str(args.task / 'atom_task_ce_scores.safetensors'))['atom_task_ce_scores'].double().numpy()
    n = load_file(str(args.nll / 'atom_nll_scores.safetensors'))['atom_nll_scores'].double().numpy()
    tf = json.loads((args.task / 'frozen_selection.json').read_text())
    nf = json.loads((args.nll / 'frozen_selection.json').read_text())
    for field in ('manifest_sha256', 'response_sha256', 'probe_bank_sha256'):
        if tf[field] != nf[field]:
            raise ValueError('coordinate provenance differs: ' + field)
    if n.shape != (3, len(t)) or not np.isfinite(n).all() or not np.isfinite(t).all():
        raise ValueError('invalid gradient data')
    tid = tf['selections']['task_ce_gradient']['global_ids']
    nid = nf['selections']['nll_gradient']['global_ids']
    if len(tid) != 256 or len(nid) != 256:
        raise ValueError('fixed 256 budget required')
    def response(ids):
        return {'task_linear_change': float(t[ids].sum()),
                'nll_segment_linear_change': n[:, ids].sum(1).tolist()}
    bounds = .95 * n[:, nid].sum(1)
    if not (bounds < 0).all():
        raise ValueError('expected descent on all three NLL segments')
    # One predeclared optimistic experiment: retain 95% of NLL endpoint
    # descent in each segment, minimize task gradient at exactly 256 edits.
    scale = np.maximum(np.max(np.abs(n), axis=1), 1e-12)
    solved = linprog(t / max(np.max(np.abs(t)), 1e-12),
                     A_ub=n / scale[:, None], b_ub=bounds / scale,
                     A_eq=np.ones((1, len(t))), b_eq=[256],
                     bounds=(0, 1), method='highs')
    result = {'scope': 'one continuous LP relaxation using construction gradients only; fractional actions are not deployable; no evaluated model or novelty claim',
              'task_endpoint': response(tid), 'nll_endpoint': response(nid),
              'nll_constraint': bounds.tolist(), 'success': bool(solved.success),
              'message': solved.message}
    if solved.success:
        x = solved.x
        result['relaxation'] = {'task_linear_change': float(t @ x),
                                'nll_segment_linear_change': (n @ x).tolist(),
                                'fractional_coordinates': int(((x > 1e-7) & (x < 1-1e-7)).sum()),
                                'task_descent_fraction_of_task_optimum': float((t @ x) / t[tid].sum())}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
