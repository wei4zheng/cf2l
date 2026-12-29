"""Cross-fitted two-line tests."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import stdtr
from joblib import Parallel, delayed
from .learners import LEGACY, fold_ids, predict, ranks, residual, select


def inputs(y, x, Z, cluster):
    y, x, z = (np.asarray(a, float) for a in (y, x, Z))
    c = np.asarray(cluster)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError('Z must be a matrix without missing or infinite values')
    if not (y.shape == x.shape == c.shape == (len(z),)):
        raise ValueError('Incompatible input dimensions')
    if not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError('Nonfinite y or x')
    return y, x, z, c


def partition(cluster, rng, frac_a=.3):
    order = ranks(cluster, rng)
    n = round(frac_a * len(np.unique(cluster)))
    a, b = np.flatnonzero(order < n), np.flatnonzero(order >= n)
    return a, b, (order[b] - n) % 4


def split(cluster, frac_a=.3, rng=None):
    return partition(cluster, np.random.default_rng(rng), frac_a)[:2]


def choose_models(data, f, rng, learner):
    y, x, z, c = data
    if learner not in ('cv', 'cv_legacy'):
        return (learner, learner), None
    candidates = LEGACY if learner == 'cv_legacy' else None
    a, b = [select(z, w, c, f, rng, candidates) for w in (y, x)]
    return (a[0], b[0]), (a[1], b[1])


def regression(d, y, c, cr1=False):
    labels, ids = np.unique(c, return_inverse=True)
    inv = np.linalg.pinv(d)
    beta = inv @ y
    score = inv * (y - d @ beta)
    sums = np.stack([np.bincount(ids, weights=s) for s in score])
    cov = sums @ sums.T
    if cr1:
        cov *= len(labels)/(len(labels)-1)*(len(y)-1)/(len(y)-d.shape[1])
    return beta, cov


def spline_basis(x, count):
    if x.min() == x.max():
        return lambda q: np.zeros((len(q), 3))
    inner = np.unique(np.quantile(x, np.arange(1, count+1)/(count+1)))
    inner = inner[(inner>x.min()) & (inner<x.max())]
    knots = np.r_[[x.min()]*4, inner, [x.max()]*4]
    return lambda q: BSpline.design_matrix(q, knots, 3).toarray()[:, 1:]


def spline_fit(data, f, names, grid, knots=3):
    y, x, z, c = data
    basis = spline_basis(x, knots)
    r = np.column_stack([residual(z, w, f, names[1]) for w in basis(x).T])
    beta, cov = regression(r, residual(z, y, f, names[0]), c)
    return basis(grid), beta, cov


def choose_cut(y, x, Z, cluster, method='pd', learners=('shallow','shallow'),
               rng=None, folds=3, cut_range=(.2,.8), feasible=None):
    """Use only the supplied selection sample."""
    data = inputs(y, x, Z, cluster)
    y, x, z, c = data
    rng = np.random.default_rng(rng)
    grid = np.linspace(*np.quantile(x, cut_range), 100)
    if method == 'pd':
        zz = z[rng.choice(len(x), 300, replace=len(x)<300)]
        test = np.column_stack((np.repeat(grid, 300), np.tile(zz, (100,1))))
        curve = predict('deep', np.column_stack((x,z)), y, test).reshape(100,300).mean(1)
    elif method == 'spline':
        B, beta, _ = spline_fit(data, fold_ids(c, folds, rng), learners, grid)
        curve = B @ beta
    else:
        raise ValueError(method)
    proposal = grid[curve.argmax()]
    if feasible is None:
        return proposal
    idx = np.flatnonzero(feasible(grid))
    return proposal, grid[idx[curve[idx].argmax()]] if idx.size else None


def supported(grid, x, c, f):
    """Only X, cluster labels and their assigned folds enter support checks."""
    def enough(mask):
        n = mask.sum()
        return (n >= 220 and len(np.unique(c[mask])) >= 10 and
                n - np.unique(f[mask], return_counts=True)[1].max() >= 150)
    return [enough(x <= t) and enough(x > t) for t in grid]


def segment_test(y, x, Z, cluster, cut, learners, folds, rng=None):
    """Report CR0 SE and both raw and cluster-adjusted t statistics."""
    y, x, z, c = inputs(y, x, Z, cluster)
    f = fold_ids(c, folds, np.random.default_rng(rng))
    result = {}
    for side, mask, sign in [('left', x<=cut, -1), ('right', x>cut, 1)]:
        labels, ids = np.unique(c[mask], return_inverse=True)
        G, n = len(labels), len(ids)
        r = result[side] = dict(n=n, G=G, slope=None, se=None, t=None,
                                t_raw=None, p=1., flag='insufficient')
        fm = f[mask]
        if G < 10 or any(sum(fm != k)<150 for k in np.unique(fm)):
            continue
        yr, xr = [residual(z[mask], w[mask], fm, name)
                  for w, name in zip((y,x), learners)]
        xx = xr @ xr
        r['flag'] = 'degenerate'
        if xx == 0:
            continue
        beta = xr @ yr / xx
        se = np.linalg.norm(np.bincount(ids, weights=xr*(yr-beta*xr))) / xx
        if se == 0:
            continue
        t = beta/se*np.sqrt((G-1)/G)
        r.update(slope=beta, se=se, t_raw=beta/se, t=t, p=stdtr(G-1, sign*t), flag=None)
    p = max(v['p'] for v in result.values())
    return dict(**result, cut=cut, learners=learners, p=p, hit=bool(p<.05))


def _one(data, methods, learner, seed, plan, cut_range, constrain, split_sample):
    rng = np.random.default_rng(seed)
    if not split_sample:
        a = b = np.arange(len(data[0]))
        fb = fold_ids(data[-1], 4, rng)
    elif plan is None:
        a, b, fb = partition(data[-1], rng)
    else:
        a, b, fb = plan
        if np.intersect1d(data[-1][a], data[-1][b]).size:
            raise ValueError('A and B share clusters')
    A, B = [tuple(w[idx] for w in data) for idx in (a,b)]
    fa = fold_ids(A[-1], 3, rng) if learner in ('cv', 'cv_legacy') or 'spline' in methods else None
    names, errors = choose_models(A, fa, rng, learner)
    # Reuse pooled CV error. Fixed learners need their own diagnostic folds.
    var = np.var(A[1])
    if errors is None:
        folds = fa if fa is not None else fold_ids(A[-1], 3, np.random.default_rng(0))
        mse = np.mean(residual(A[2], A[1], folds, names[1])**2)
    else:
        mse = errors[1][names[1]]
    r2 = float(1-mse/var) if var else 0.
    auto = cut_range == 'auto'
    q = max(.05, 220/max(1,len(b)))
    check = None
    if auto and constrain:
        folds_b = fold_ids(B[-1], fb, rng)
        fb = folds_b
        check = lambda grid: supported(grid, B[1], B[-1], folds_b)
    out = {}
    for method in methods:
        proposal = actual = None
        if not auto or q < .5 or (q == .5 and constrain):
            bounds = (q, 1-q) if auto else cut_range
            choice = choose_cut(*A, method, names, rng, fa, bounds, check)
            proposal, actual = choice if check else (choice, choice)
        if actual is None:
            row = dict(p=1., hit=False, left=dict(flag='insufficient'),
                       right=dict(flag='insufficient'), learners=names, reason='no_candidate')
        else:
            row = segment_test(*B, actual, names, fb, rng)
        # Preserve the A-only selection for replay. Slopes use test_cut.
        row.update(cut=proposal, test_cut=actual, mse=errors, r2_x=r2)
        out[method] = row
    return out


def inverted_u_test(y, x, Z, cluster, n_splits=5, cut='spline', learner='cv',
                    seed=None, n_jobs=1, plans=None, rngs=None, cut_range=(.2,.8),
                    max_r2=.8, constrain=True, split_sample=True):
    """Pass a tuple of methods to share selection. Plans contain (A, B, B folds)."""
    if not split_sample and plans is not None:
        raise ValueError('Plans require split_sample=True')
    data = inputs(y, x, Z, cluster)
    methods = (cut,) if isinstance(cut, str) else tuple(cut)
    seeds = np.random.SeedSequence(seed).spawn(n_splits) if rngs is None else rngs
    if len(seeds)!=n_splits or (plans is not None and len(plans)!=n_splits):
        raise ValueError('Expected one seed and plan per split')
    rows = Parallel(n_jobs=n_jobs)(delayed(_one)(data, methods, learner, s,
        None if plans is None else plans[i], cut_range, constrain, split_sample) for i,s in enumerate(seeds))
    results = {}
    for m in methods:
        splits = [r[m] for r in rows]
        valid = sum(all(r[s]['flag'] is None for s in ('left','right')) for r in splits)
        eligible = sum(all(r[s]['flag'] != 'insufficient' for s in ('left','right'))
                       for r in splits)
        scores = [r['r2_x'] for r in splits]
        r2 = float(np.median(scores))
        # Fixed-range callers compare the complete historical split dictionaries.
        if cut_range != 'auto' or not constrain:
            for row in splits:
                row.pop('r2_x')
                row.pop('test_cut')
                if row.pop('reason', None) == 'no_candidate':
                    for key in ('cut', 'mse', 'learners'):
                        row.pop(key)
        reason = None
        if max_r2 is not None and r2 > max_r2:
            reason = 'r2_x_exceeds_max_r2'
        elif 3*eligible < 2*n_splits:
            reason = 'no_candidate' if any(r.get('reason') or 'cut' not in r for r in splits) else 'insufficient'
        p = None if reason else min(1., 2*np.median([r['p'] for r in splits]))
        hit = p is not None and bool(p<.05)
        verdict = 'undetermined' if p is None else 'inverted_u' if hit else 'not_shown'
        results[m] = dict(p=p, hit=hit, verdict=verdict, valid_splits=valid,
                          single=splits[0]['hit'], splits=splits, reason=reason,
                          r2_x=r2, r2_x_splits=scores, max_r2=max_r2, eligible_splits=eligible)
    return results[cut] if isinstance(cut, str) else results


def test_at(y, x, Z, cluster, cut, learner='cv', seed=None, folds=5):
    data = inputs(y, x, Z, cluster)
    rng = np.random.default_rng(seed)
    f = fold_ids(data[-1], folds, rng)
    names, errors = choose_models(data, f, rng, learner)
    return dict(segment_test(*data, cut, names, f, rng), mse=errors)
