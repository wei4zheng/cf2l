"""Threshold and smooth confounding (Supplement S3): four designs with 500 data sets each.

The feature X has no effect on the outcome. The controls enter X and Y through
indicator functions (threshold) or through tanh, sine and exponential terms
(smooth). These designs were added after the main simulation and played no part
in the choice of learners.
"""
import os
import sys
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'OMP_THREAD_LIMIT', 'LOKY_MAX_CPU_COUNT'):
    os.environ[key] = '1'
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import numpy as np
from scipy.special import ndtr
import cf2l as cf
import fast  # same results as the quadratic learner of the package, less CPU time

OUT = HERE/'results'/'rows'
DESIGNS = {1: ('threshold', 2000), 2: ('smooth', 2000), 3: ('threshold', 5000), 4: ('smooth', 5000)}
REPS = 500


def standard(w):
    return (w-w.mean())/w.std()


def baseline(n, seed):
    rng = np.random.default_rng(seed)
    u = rng.normal(0, .3, 100)
    idx = np.arange(10)
    z = rng.normal(size=(n, 10))@np.linalg.cholesky(.3**abs(np.subtract.outer(idx, idx))).T
    a, b, c, d, e, f, h, j = z.T[:8]
    m = .5*a+.5*e*e-.5*f*h+.3*abs(j)
    cl = np.repeat(np.arange(100), n//100)
    return rng, u[cl], z, m, cl


def generate(j, seed):
    kind, n = DESIGNS[j]
    rng, u, z, m, cl = baseline(n, seed)
    a, b, c, d = z.T[:4]
    if kind == 'threshold':
        q = (a > .3).astype(float)+(b > .3)+((c > -.3) & (d > 0))
    else:
        q = np.tanh(1.5*a)+np.sin(1.5*b)+np.exp(-c**2)
    qs = standard(q)
    w = qs+np.sqrt(.4/.6)*rng.normal(size=n)
    x = ndtr(standard(w))
    y = m-.8*qs**2+u+rng.normal(size=n)
    return (y, x, z, cl), np.corrcoef(q, w)[0, 1]**2


def segments(data, seed, cut_range):
    out = {}
    for learner in ('cv', 'linear'):
        r = cf.inverted_u_test(*data, learner=learner, cut_range=cut_range, seed=seed, n_splits=5)
        out[learner] = {k: r[k] for k in ('hit', 'p', 'reason')}
    return out


def trial(j, i):
    seed = [20270401, i, j]
    data, r2 = generate(j, seed)
    row = dict(n=len(data[0]), r2=r2, original=segments(data, seed+[2], (.2, .8)))
    if row['n'] == 5000:
        row['auto'] = segments(data, seed+[2], 'auto')
    row['other'] = {f.__name__: f(*data)['hit'] for f in (cf.quadratic, cf.lind_mehlum, cf.two_lines)}
    return dict(row, j=j, i=i, seed=seed)


def clean(x):
    if isinstance(x, dict):
        return {a: clean(b) for a, b in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(b) for b in x]
    if isinstance(x, (np.generic, np.ndarray)):
        return clean(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def path(j, i):
    return OUT/f'{j:02}_{i:04}.json'


def job(j, i):
    start = time.perf_counter()
    row = dict(trial(j, i), seconds=time.perf_counter()-start)
    p = path(j, i)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(row), allow_nan=False), encoding='utf8')
    tmp.replace(p)
    return p.name, round(row['seconds'], 1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--jobs', type=int, default=1, help='worker processes')
    parser.add_argument('--only', nargs='+', help='checkpoint stems, for example 01_0000 (design 1, data set 0)')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(j, i) for i in range(REPS) for j in DESIGNS
            if (not args.only or path(j, i).stem in args.only) and not path(j, i).exists()]
    print('to do', len(todo), flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for done in as_completed([pool.submit(job, j, i) for j, i in todo]):
            print(*done.result(), flush=True)
