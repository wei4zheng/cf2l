"""Fixed formal design. Values are (seed ID, repetitions)."""
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar

GROUPS = {
    'R': (2000,100,dict(R60=(1,500),R70=(2,500),R75=(3,500),R80=(4,500),R85=(5,500),R89=(6,200),
                          Q75=(34,500),N75=(35,500))),
    'A': (2000,100,dict(G2=(7,1000),G4=(8,1000),K1=(9,1000),K2=(10,1000),
                        G8=(11,1000),U1=(12,1000),S1=(13,1000))),
    'B': (5000,100,dict(G2=(14,1000),G4=(15,1000),K1=(16,1000),K2=(17,1000),
                        G8=(18,1000),U1=(19,1000),P1=(20,500),E1=(21,500),T1=(22,500),R75=(23,500))),
    'C': (2000,100,dict(G1=(24,500),P1=(25,500),P2=(26,500),E1=(27,500),T1=(28,500),V1=(29,500),
                         O1=(36,500),O2=(37,500))),
    'D': (2000,30,dict(C1=(30,500),C2=(31,500),C3=(32,500))),
    'E': (500,25,dict(G2=(33,500))),
}


def mixture(x):
    return np.exp(-.5*((x-.25)/.04)**2)+.9*np.exp(-.5*((x-.75)/.18)**2)


grid = np.linspace(0,1,10001)
j = mixture(grid).argmax()
peak2 = minimize_scalar(lambda t: -mixture(t), bounds=(grid[j-1],grid[j+1]),
                        method='bounded', options={'xatol':1e-13}).x
TRUTH = dict(G1=.5,G2=.25,G4=None,K1=None,P1=.88,P2=peak2,E1=.78,C3=.25)


def serial(values, cl):
    for i in range(1,len(values)):
        if cl[i] == cl[i-1]:
            values[i] = .6*values[i-1]+.8*values[i]
    return values


def make(case, n, G, rng):
    sizes = n//G + (np.arange(G)<n%G)
    if case == 'U1':
        sizes[:5] = round(.12*n)
        rest = n-sum(sizes[:5])
        sizes[5:] = rest//(G-5)+(np.arange(G-5)<rest%(G-5))
    cl = np.repeat(np.arange(G), sizes)
    u = rng.normal(0,.3,G)
    if case.startswith('R') or case in ('M1','Q75','N75','O1','O2'):
        z = rng.uniform(-2,2,(n,10))
        s = z[:,:3].sum(axis=1)
        if case=='O2':
            w1 = z[:,:3].prod(axis=1)/(4/3)**1.5
            x = w1+np.sqrt(.25/.75)*rng.normal(size=n)
            return -w1**2+u[cl]+rng.normal(size=n),x,z,cl
        sigma = .7
        if case not in ('M1','R89'):
            r2 = .75 if case=='O1' else int(case[1:])/100
            sigma = np.sqrt(4*(1-r2)/r2)
        x = s+sigma*rng.normal(size=n)
        if case=='O1':
            m = 2.5*np.cos(2.5*s/2)
        elif case=='N75':
            m = -3.3*abs(s)
        else:
            m = (-.15 if case=='Q75' else -.8)*s**2
        return m+u[cl]+rng.normal(size=n),x,z,cl

    idx = np.arange(10)
    z = rng.normal(size=(n,10))@np.linalg.cholesky(.3**abs(np.subtract.outer(idx,idx))).T
    if case=='S1':
        serial(z,cl)
    a,b,c,d,e,f,h,j = z.T[:8]
    q = .6*np.sin(a)+.4*(b*b-1)+.3*c*d
    m = .5*a+.5*e*e-.5*f*h+.3*abs(j)
    if case=='V1':
        hidden = rng.normal(size=n)
        w = q+.4*hidden+rng.normal(0,.6,n)
        m -= .3*(hidden**2-1)
    else:
        w = q+rng.normal(0,.6,n)
    s = (w-w.mean())/w.std()
    x = ndtr(s)
    if case in ('G8','C2'):
        m -= (5 if case=='G8' else 2)*(ndtr((q-w.mean())/w.std())-.5)**2
    elif case!='V1':
        if case=='G1':
            v = -(x-.5)**2
        elif case in ('G2','C3'):
            v = x*np.exp(-4*x)
        elif case in ('G4','U1','C1','S1','T1'):
            v = np.minimum(x,.4)
        elif case=='K1':
            v = np.minimum(x,.25)
        elif case=='K2':
            raw = np.exp(.8*s)
            x = np.minimum(raw/np.quantile(raw,.995),1)
            v = np.log1p(8*x)
        elif case=='P1':
            v = np.exp(-.5*((x-.88)/.08)**2)
        elif case=='P2':
            v = mixture(x)
        elif case=='E1':
            v = np.exp(-.5*((x-.78)/.15)**2)
        else:
            raise ValueError(case)
        effect = (.5 if case=='K1' else .25)*v/v.std()
        # Stress trials add the curve before the intercept and error.
        if case in ('U1','C1','C3','P1','P2','E1'):
            m += effect
        if case=='U1':
            m += rng.normal(0,.3,G)[cl]*(x-x.mean())/x.std()
    err = rng.normal(size=n)
    y = m+u[cl]+(serial(err,cl) if case=='S1' else err)
    if case in ('G1','G2','G4','K1','K2','S1','T1'):
        y += effect
    if case=='T1':
        y[np.argsort(x)[-round(.013*n):]] -= 1.5
    return y,x,z,cl
