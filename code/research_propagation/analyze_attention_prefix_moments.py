"""Fit on two fixed train segments; audit prefix kernels on two others."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def relative_error(mm, md, dd, coefficient):
    if (dd <= 0).any():
        raise ValueError('nonzero prefix target energy required')
    return ((mm * coefficient.square() - 2 * md * coefficient + dd[..., None]) / dd[..., None]).clamp_min(0)


def fit_and_audit(mm, md, dd):
    if mm.shape != md.shape or mm.shape[:-1] != dd.shape or mm.shape[0] != 4:
        raise ValueError('four aligned segment moments required')
    if not all(torch.isfinite(t).all() for t in (mm, md, dd)) or (mm < 0).any():
        raise ValueError('finite nonnegative second moments required')
    train_mm, train_md, train_dd = mm[:2].sum(0), md[:2].sum(0), dd[:2].sum(0)
    audit_mm, audit_md, audit_dd = mm[2:].sum(0), md[2:].sum(0), dd[2:].sum(0)
    c = train_md / train_mm.clamp_min(1e-30)
    train_error = relative_error(train_mm, train_md, train_dd, c)
    chosen = train_error.argmin(-1)
    audit_error = relative_error(audit_mm, audit_md, audit_dd, c)
    return {'coefficient': c, 'chosen': chosen, 'train_error': train_error, 'audit_error': audit_error,
            'audit_mm': audit_mm, 'audit_md': audit_md, 'audit_dd': audit_dd}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection', type=Path, required=True)
    p.add_argument('--activation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads((args.collection / 'summary.json').read_text())
    tensors = load_file(str(args.collection / 'moments.safetensors'))
    stats = fit_and_audit(tensors['mm'].double(), tensors['md'].double(), tensors['dd'].double())
    activation = json.loads(args.activation.read_text())
    rows = []
    for l, layer in enumerate(metadata['protocol']['layers']):
        raw = sorted([r for r in activation['records'] if r['layer'] == layer and r['segment'] in [0, 1]], key=lambda r:r['segment'])
        if len(raw) != 2:
            raise ValueError('two construction activation segments required')
        z = torch.tensor([r['first_token'] for r in raw], dtype=torch.float64)
        z2 = z.square().mean(0)
        raw_c = z.mean(0) / z2.clamp_min(1e-30)
        for head in range(stats['chosen'].shape[1]):
            j = int(stats['chosen'][l,head])
            raw_errors = relative_error(stats['audit_mm'][l,head], stats['audit_md'][l,head], stats['audit_dd'][l,head], raw_c)
            rows.append({'layer': layer, 'kv_head': head, 'chosen_column_train_only': j,
                         'train_relative_residual': float(stats['train_error'][l,head,j]),
                         'audit_relative_residual': float(stats['audit_error'][l,head,j]),
                         'chosen_coefficient': float(stats['coefficient'][l,head,j]),
                         'attention_fitted_396_audit': float(stats['audit_error'][l,head,396]),
                         'raw_activation_396_audit': float(raw_errors[396])})
    result = {'scope': 'conditional V-kernel scalar fit; exploratory reused train segments, not quality guarantee or integer compiler',
              'construction_segments': [0, 1], 'audit_segments': [2, 3],
              'collection': str(args.collection), 'rows': rows}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
