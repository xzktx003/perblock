"""Shared terminal Fisher geometry; no full-Hessian or safety guarantee."""
import math
import torch
import itertools
import numpy as np


def fisher_cotangent(probabilities, noise):
    """Zero-mean unit-covariance noise gives CE Fisher covariance / token count."""
    p = probabilities.detach()
    r = noise.detach()
    if p.ndim != 2 or p.shape != r.shape or p.shape[0] == 0:
        raise ValueError('nonempty token-by-vocabulary arrays required')
    if not torch.isfinite(p).all() or not torch.isfinite(r).all() or (p < 0).any():
        raise ValueError('invalid probabilities or noise')
    if not torch.allclose(p.sum(-1), torch.ones(p.shape[0], device=p.device, dtype=p.dtype), atol=1e-5):
        raise ValueError('probabilities must sum to one')
    a = p.sqrt()*r
    return (a-p*a.sum(-1,keepdim=True))/math.sqrt(p.shape[0])


def sketch_gram(features):
    v = torch.as_tensor(features, dtype=torch.float64)
    if v.ndim != 2 or not v.shape[0] or not torch.isfinite(v).all():
        raise ValueError('finite projection-by-layer matrix required')
    return v.t() @ v / v.shape[0]


def cross_residual(gram, layers):
    k = torch.as_tensor(gram, dtype=torch.float64)
    if len(set(layers)) != len(layers):
        raise ValueError('duplicate layer')
    return sum(float(k[i,j]) for pos,i in enumerate(layers) for j in layers[pos+1:])


def paired_quadratic_estimate(features, left, right):
    """Shared-projection contrast for two frozen sets, not a finite-step bound.

    Standard error concerns Monte Carlo projection noise conditional on the
    same fixed input/directions; it does not measure dataset generalization.
    """
    v = np.asarray(features, dtype=np.float64)
    if v.ndim != 2 or len(v) < 2 or not np.isfinite(v).all():
        raise ValueError('at least two finite projection rows required')
    for group in (left, right):
        if not group or len(set(group)) != len(group) or any(
                not isinstance(i, (int, np.integer)) or i < 0 or i >= v.shape[1] for i in group):
            raise ValueError('nonempty unique valid layer indices required')
    differences = .5*(v[:,left].sum(1)**2-v[:,right].sum(1)**2)
    return {'left_minus_right_quadratic':float(differences.mean()),
            'projection_standard_error':float(differences.std(ddof=1)/math.sqrt(len(v))),
            'projections':len(v)}


def next_conditional_layer(linear, gram, selected):
    """One new layer under the current model's diagonal quadratic surrogate."""
    g = np.asarray(linear, dtype=np.float64)
    k = np.asarray(gram, dtype=np.float64)
    if g.ndim != 1 or k.shape != (len(g),len(g)) or not np.isfinite(g).all() or not np.isfinite(k).all():
        raise ValueError('finite compatible derivative and Gram required')
    if len(set(selected)) != len(selected) or any(i < 0 or i >= len(g) for i in selected):
        raise ValueError('invalid selected layers')
    available = [i for i in range(len(g)) if i not in selected]
    if not available:
        raise ValueError('no remaining layer')
    scores = g+.5*np.diag(k)
    return min(available, key=lambda i:(scores[i],i))


def exact_quadratic_selection(linear, gram, budget):
    """Exact fixed-cardinality minimizer of the supplied small layer surrogate.

    Does not minimize actual model loss; enumeration cost is part of acquisition.
    """
    g = np.asarray(linear,dtype=np.float64)
    k = np.asarray(gram,dtype=np.float64)
    if g.ndim!=1 or k.shape!=(len(g),len(g)) or not 0<budget<=len(g):
        raise ValueError('invalid quadratic shapes or budget')
    if not np.isfinite(g).all() or not np.isfinite(k).all() or not np.allclose(k,k.T):
        raise ValueError('finite symmetric Gram required')
    diagonal = g+.5*np.diag(k)
    choices = itertools.combinations(range(len(g)),budget)
    best, value, evaluated = None, float('inf'), 0
    while True:
        chunk = list(itertools.islice(choices,50000))
        if not chunk:
            break
        c = np.asarray(chunk)
        score = diagonal[c].sum(1)
        for i in range(budget):
            for j in range(i+1,budget):
                score += k[c[:,i],c[:,j]]
        pos = int(score.argmin())
        if float(score[pos]) < value:
            best,value = c[pos].tolist(),float(score[pos])
        evaluated += len(chunk)
    return {'layers':best,'surrogate_change':value,'combinations_evaluated':evaluated,
            'diagonal_only_layers':np.argsort(diagonal,kind='stable')[:budget].tolist()}
