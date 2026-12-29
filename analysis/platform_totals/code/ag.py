import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python ag.py    Load monthly analysis utilities for main.py.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw import *
def fit(X,y,c,bins=10,tail=False,fe=0):
    n,p=X.shape
    g=k.groups(c); G=g.max()+1
    gram=X.T@X
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-15 if tail else 1e-12)
    b=inv@(X.T@y)
    e=y-X@b
    scores=np.column_stack([np.bincount(g,weights=e*d) for d in X.T])
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    inf=scores@inv*np.sqrt(G/(G-1)*(1 if tail else (n-1)/(n-rank-fe)))
    cov=inf.T@inf
    m=X[:,bins:].mean(0)
    H=np.c_[np.eye(bins),np.tile(m,(bins,1))]
    return dict(n=n,G=G,beta=b,cov=cov,control_mean=m,mean=H@b,se=np.linalg.norm(inf@H.T,axis=0)),inf
def matrix(d,z,bins=10):
    return np.column_stack([np.eye(bins)[d.bin],z])
