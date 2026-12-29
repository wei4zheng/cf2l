"""Invert studentized comparisons on a finite grid."""
import numpy as np
from .core import inputs, fold_ids, choose_models, spline_fit, spline_basis


def select_knots(data, f):
    y, x, z, _ = data
    counts = [3, 5, 8, 12, 16, 20]
    errors = []
    for count in counts[:-1]:
        design = np.column_stack((np.ones(len(x)), z, spline_basis(x, count)(x)))
        error = 0.
        for k in np.unique(f):
            v = f == k
            beta = np.linalg.lstsq(design[~v], y[~v], rcond=None)[0]
            error += np.sum((y[v]-design[v]@beta)**2)
        errors.append(error)
    return counts[np.argmin(errors)+1]


def peak_set(y, x, Z, cluster, level=.95, n_grid=100, n_draws=2000,
             seed=None, learner='cv', folds=5, knots=3):
    data = inputs(y, x, Z, cluster)
    rng = np.random.default_rng(seed)
    c = data[-1]
    G = len(np.unique(c))
    f = fold_ids(c, folds, rng)
    names, errors = choose_models(data, f, rng, learner)
    grid = np.linspace(*np.quantile(x, [.05,.95]), n_grid)
    if knots == 'cv':
        knots = select_knots(data, f)
    B, beta, V = spline_fit(data, f, names, grid, knots)
    V *= G/(G-1)
    curve = B @ beta
    se = np.sqrt(np.maximum(0, ((B@V)*B).sum(1)))
    draws = rng.multivariate_normal(np.zeros(len(beta)), V, n_draws)
    sims = (draws @ B.T) / np.sqrt(rng.chisquare(G-1, (n_draws,1))/(G-1))
    keep = np.ones(n_grid, bool)
    for i, b in enumerate(B):
        d = B-b
        sd = np.sqrt(np.maximum(0, ((d@V)*d).sum(1)))
        ok = sd >= 1e-10
        if ok.any():
            stat = ((curve[ok]-curve[i])/sd[ok]).max()
            null = ((sims[:,ok]-sims[:,i,None])/sd[ok]).max(1)
            keep[i] = stat <= np.quantile(null, level)
    points = grid[keep]
    return dict(knots=B.shape[1]-3, point=grid[curve.argmax()], points=points.tolist(), lo=points[0],
        hi=points[-1], width=points[-1]-points[0], left=bool(keep[0]), right=bool(keep[-1]),
        interior=not (keep[0] or keep[-1]), continuous=bool(np.all(np.diff(np.flatnonzero(keep))==1)),
        grid=grid.tolist(), curve=curve.tolist(), se=se.tolist(), learners=names, mse=errors)
