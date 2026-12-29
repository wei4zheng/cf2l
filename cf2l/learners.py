"""Cluster folds and nuisance regressions."""
import numpy as np
import sys

# Avoid loading optional console formatting in restricted worker processes.
_skip = 'rich' not in sys.modules
if _skip:
    sys.modules['rich'] = None
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline import make_pipeline
finally:
    if _skip:
        del sys.modules['rich']

LEGACY = ('linear', 'shallow', 'linear+shallow', 'deep')


NAMES = LEGACY + ('quadratic', 'quadratic+shallow')


def ranks(cluster, rng):
    labels, idx = np.unique(cluster, return_inverse=True)
    return rng.permutation(len(labels))[idx]


def fold_ids(cluster, k, rng):
    if np.isscalar(k):
        return ranks(cluster, rng) % k
    f = np.asarray(k)
    if f.shape != cluster.shape or len(np.unique(f)) < 2:
        raise ValueError('Expected at least two folds with one label per row')
    if any(len(np.unique(f[cluster == g])) != 1 for g in np.unique(cluster)):
        raise ValueError('A cluster crosses folds')
    return f


def predict(name, z, y, test):
    if name == 'deep':
        model = HistGradientBoostingRegressor(max_iter=150, learning_rate=.08,
            max_leaf_nodes=15, min_samples_leaf=20, random_state=42)
        return model.fit(z, y).predict(test)
    if name not in NAMES:
        raise ValueError(name)
    base = 0
    if name != 'shallow':
        steps = [StandardScaler()]
        if name.startswith('quadratic'):
            steps.extend([PolynomialFeatures(2, include_bias=False), StandardScaler()])
        model = make_pipeline(*steps, RidgeCV(alphas=np.logspace(-3, 4, 15)))
        model.fit(z, y)
        base = model.predict(test)
        if name in ('linear', 'quadratic'):
            return base
        y = y - model.predict(z)
    tree = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05,
        max_leaf_nodes=6, min_samples_leaf=30, l2_regularization=1.,
        early_stopping=True, validation_fraction=.2, n_iter_no_change=10, random_state=42)
    return base + tree.fit(z, y).predict(test)


def residual(z, y, f, name):
    r = np.empty(len(y))
    for k in np.unique(f):
        v = f == k
        r[v] = y[v] - predict(name, z[~v], y[~v], z[v])
    return r


def select(Z, target, cluster, k, rng, candidates=None):
    """Return the winner and pooled out-of-fold MSEs on shared folds."""
    z = np.asarray(Z, float)
    if not np.isfinite(z).all():
        raise ValueError('Z contains missing or infinite values')
    f = fold_ids(np.asarray(cluster), k, rng)
    if candidates is None:
        candidates = LEGACY if z.shape[1] > 60 else NAMES
    errors = {n: np.mean(residual(z, np.asarray(target), f, n)**2) for n in candidates}
    return min(errors, key=errors.get), errors
