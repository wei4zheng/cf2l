"""Linear-control benchmarks with cluster CR1 covariance."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import t, norm
from .core import regression, inputs


def quadratic(y, x, Z, cluster):
    y,x,z,c = inputs(y,x,Z,cluster)
    b,V = regression(np.column_stack((x,x*x,np.ones(len(x)),z)),y,c,True)
    a,d = b[:2]
    se = np.sqrt(V.diagonal())
    crit = t.ppf(.975,len(np.unique(c))-1)
    p = -a/(2*d)
    grad = np.array([-1/(2*d),a/(2*d*d)])
    hw = norm.ppf(.975)*np.sqrt(grad@V[:2,:2]@grad)
    return dict(hit=bool(a>crit*se[0] and d< -crit*se[1]), beta=b.tolist(),
                se=se.tolist(), cov=V[:2,:2].tolist(), point=p, interval=[p-hw,p+hw])


def lind_mehlum(y,x,Z,cluster):
    q = quadratic(y,x,Z,cluster)
    lo,hi = np.min(x),np.max(x)
    D = np.array([[1,2*lo],[1,2*hi]])
    ts = (D@q['beta'][:2])/np.sqrt((D@q['cov']@D.T).diagonal())
    crit = t.ppf(.95,len(np.unique(cluster))-1)
    return dict(hit=bool(ts[0]>crit and ts[1]< -crit and lo<q['point']<hi),
                t=ts.tolist(), point=q['point'], interval=q['interval'])


def two_lines(y,x,Z,cluster):
    y,x,z,groups = inputs(y,x,Z,cluster)
    distinct = np.unique(x)
    if distinct.size < 8:
        return dict(hit=False, reason='too_few_distinct')
    z = z[:, np.ptp(z, axis=0) > 0]
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    labels,cl = np.unique(groups,return_inverse=True)
    G = len(labels)
    two = t.ppf(.975,G-1)
    if x.min()<0 or x.max()>1:
        x = (x-x.min())/np.ptp(x)
        distinct = np.unique(x)
    # Cubic additive smooth with second-difference penalty and GCV
    knots=np.r_[np.zeros(4),np.arange(1,7)/7,np.ones(4)]
    B=BSpline.design_matrix(x,knots,3).toarray()
    D=np.column_stack((B,z))
    gram=D.T@D
    rhs=D.T@y
    pen=np.zeros_like(gram)
    diff=np.diff(np.eye(10),n=2,axis=0)
    pen[:10,:10]=diff.T@diff
    invs=np.linalg.inv(gram+np.logspace(-5,6,45)[:,None,None]*pen)
    betas=invs@rhs
    rss=y@y-2*betas@rhs+np.sum((betas@gram)*betas,axis=1)
    df=np.einsum('ijk,kj->i',invs,gram)
    j=np.argmin(rss/(len(x)-df)**2)
    pd=B@betas[j,:10]
    peak=pd.argmax()
    # cluster sandwich at the peak, holding Z at its means
    row=np.r_[B[peak],z.mean(0)]
    score=(D@(invs[j]@row))*(y-D@betas[j])
    se=np.linalg.norm(np.bincount(cl,weights=score))*np.sqrt(G/(G-1))
    top=x[pd>=pd[peak]-se]
    def slopes(c):
        a=x-c
        des=np.column_stack((np.minimum(a,0),np.maximum(a,0),np.ones(len(x)),a>0,z))
        b,V=regression(des,y,cl,True)
        return b[:2]/np.sqrt(V.diagonal()[:2])
    # keep enough distinct observations for identifying the two lines
    lo,hi=distinct[[2,-4]]
    l,r=abs(slopes(np.clip(np.median(top),lo,hi)))
    c=np.clip(np.quantile(top,r/(l+r)),lo,hi)
    left,right=slopes(c)
    return dict(hit=bool(left>two and right< -two), t=[left,right], cut=c)
