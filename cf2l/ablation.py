"""Paired 2 x 2 comparisons with common split seeds."""
from .core import inverted_u_test


def ablation(y, x, Z, cluster, n_splits=5, seed=None, max_r2=.8, cut='spline',
             cut_range=(.2,.8)):
    return dict(iter_ablation(y, x, Z, cluster, n_splits, seed, max_r2, cut, cut_range))


def iter_ablation(y, x, Z, cluster, n_splits=5, seed=None, max_r2=.8, cut='spline',
                  cut_range=(.2,.8)):
    # Main first so simulations can time it separately or stop after this cell.
    for mode, learner in (('split','cv'), ('split','linear'), ('full','linear'), ('full','cv')):
        yield f'{mode}_{learner}', inverted_u_test(
            y, x, Z, cluster, n_splits, cut=cut, learner=learner,
            seed=seed, max_r2=max_r2, split_sample=mode == 'split',
            cut_range=cut_range)
