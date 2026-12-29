"""Quadratic and continuous broken-line checks with clustered inference."""
from functools import lru_cache
import numpy as np
from scipy.stats import t
from .core import inputs, regression


@lru_cache(None)
def _critical(df):
    return t.ppf([.95, .975], df)


def _fieller(b, V, k):
    # Invert the slope test: A*p**2 + B*p + C <= 0.
    u, v = b
    A = 4*(v*v-k*k*V[1, 1])
    B = 4*(u*v-k*k*V[0, 1])
    C = u*u-k*k*V[0, 0]
    inf = float('inf')
    D = B*B-4*A*C
    if A == 0:
        if B == 0:
            return ([(-inf, inf)], 'all_real') if C <= 0 else ([], 'empty')
        return ([(-inf, -C/B)] if B > 0 else [(-C/B, inf)]), 'half_line'
    if A < 0 and D <= 0:
        return [(-inf, inf)], 'all_real'
    if D < 0:
        return [], 'empty'
    q = -.5*(B+np.copysign(np.sqrt(D), B))
    lo, hi = sorted((q/A, C/q)) if q else (0., 0.)
    if A < 0:
        return [(-inf, lo), (hi, inf)], 'two_rays'
    return [(lo, hi)], None


def strict_practice(y, x, Z, cluster):
    """Return test flags, estimates and closed components of the Fieller set."""
    y, x, z, groups = inputs(y, x, Z, cluster)
    df = len(np.unique(groups))-1
    if df < 1 or len(x) <= z.shape[1]+3:
        raise ValueError('CR1 requires multiple clusters and residual degrees of freedom')
    one, two = _critical(df)
    controls = np.column_stack((np.ones(len(x)), z))
    beta, cov = regression(np.column_stack((x, x*x, controls)), y, groups, True)
    se = np.sqrt(cov.diagonal())
    b, V = beta[:2], cov[:2, :2]
    p = -b[0]/(2*b[1]) if b[1] else np.nan
    lo, hi = x.min(), x.max()
    l, h = np.quantile(x, [.1, .9])
    D = np.column_stack((np.ones(4), 2*np.array([lo, hi, l, h])))
    with np.errstate(divide='ignore', invalid='ignore'):
        ts = (D@b)/np.sqrt((D@V@D.T).diagonal())
    a = bool(b[1] < -two*se[1])
    b1 = bool(lo < p < hi and ts[0] > one and ts[1] < -one)
    b2 = bool(l < p < h and ts[2] > one and ts[3] < -one)
    parts, reason = _fieller(b, V, two)
    interval = parts[0] if reason is None else None
    c = bool(interval and lo <= interval[0] and interval[1] <= hi)

    d, slopes, slope_t = False, None, None
    if not lo < p < hi:
        skip = 'undefined_vertex' if np.isnan(p) else 'outside_range'
    elif min(np.count_nonzero(x < p), np.count_nonzero(x > p)) < 20:
        skip = 'too_few_on_one_side'
    else:
        skip = None
        r = x-p
        design = np.column_stack((np.minimum(r, 0), np.maximum(r, 0), controls))
        coef, var = regression(design, y, groups, True)
        slopes = coef[:2]
        with np.errstate(divide='ignore', invalid='ignore'):
            slope_t = slopes/np.sqrt(var.diagonal()[:2])
        d = bool(slope_t[0] > two and slope_t[1] < -two)
    return dict(a=a, b1=b1, b2=b2, c=c, d=d, S1=a, S2=a and b1,
                S3=a and b2 and c, S4=a and b2 and c and d,
                beta=beta, se=se, cov=V, point=p, endpoint_t=ts[:2],
                decile_t=ts[2:], interval=interval, fieller_set=parts,
                unbounded=reason in ('all_real', 'two_rays', 'half_line'),
                fieller_reason=reason, slopes=slopes, slope_t=slope_t, d_reason=skip)
