"""Exploratory leave-layer-and-document-out residual prediction from old probes."""
import argparse
import hashlib
import json

import numpy as np


def features(x, margin):
    return np.stack([x, x * np.abs(x), x * margin], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    with open(args.input, 'rb') as f:
        data = f.read()
    rows = json.loads(data)['audit_rows']
    layers = sorted({r['layer'] for r in rows})
    construction_ids = {r['id'] for r in rows if r['phase'] == 'construction'}
    audit_ids = {r['id'] for r in rows if r['phase'] == 'audit'}
    if construction_ids & audit_ids or not construction_ids or not audit_ids:
        raise ValueError('disjoint nonempty document groups required')
    def flatten(selected):
        return tuple(np.array([v for r in selected for v in r[key]], dtype=float)
                     for key in ('predicted_margin_changes', 'actual_margin_changes', 'anchor_margins'))
    folds, all_errors = [], {name: [] for name in ('zero', 'raw', 'linear', 'residual')}
    for layer in layers:
        train = [r for r in rows if r['layer'] != layer and r['phase'] == 'construction']
        test = [r for r in rows if r['layer'] == layer and r['phase'] == 'audit']
        x, y, m = flatten(train)
        tx, ty, tm = flatten(test)
        slope = float(x @ y / max(x @ x, 1e-12))
        f = features(x, m)
        scale = np.maximum(np.sqrt(np.mean(f * f, axis=0)), 1e-12)
        z = f / scale
        # Fixed ridge, no test-driven hyperparameter choice; no intercept so
        # zero predicted perturbation maps to zero residual.
        coef = np.linalg.solve(z.T @ z + .001 * len(x) * np.eye(3), z.T @ (y-x))
        predictions = {'zero': np.zeros_like(tx), 'raw': tx, 'linear': slope * tx,
                       'residual': tx + (features(tx, tm) / scale) @ coef}
        fold = {'held_out_layer': layer, 'train_rows': len(train), 'test_rows': len(test),
                'linear_slope': slope, 'mae': {}, 'sign_accuracy': {}}
        for name, pred in predictions.items():
            error = np.abs(pred - ty)
            all_errors[name].extend(error.tolist())
            fold['mae'][name] = float(error.mean())
            fold['sign_accuracy'][name] = float(np.mean(np.sign(pred) == np.sign(ty)))
        folds.append(fold)
    result = {'input_sha256': hashlib.sha256(data).hexdigest(),
              'scope': 'retrospective exploratory transfer test, six old layer patches on one model; not independent final evaluation or candidate-free deployment evidence',
              'folds': folds, 'pooled_mae': {name: float(np.mean(v)) for name, v in all_errors.items()}}
    with open(args.output, 'x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
