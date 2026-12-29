import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python analysis_ag.py    Load monthly analysis utilities for main.py.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ag import *
seed=20270601
def delta(r,i,j):
    b,V=r['beta'],np.asarray(r['cov'])
    d=b[i]-b[j]
    se=np.sqrt(max(0,V[i,i]+V[j,j]-2*V[i,j]))
    return dict(diff=d,se=se,t=d/se if se else None)
def tail_controls(d,control):
    def dum(s,n=None,m=0):
        s=s.astype('string').fillna('NA')
        f=s.value_counts()
        keep=f[f>=m].index[:n] if n else f[f>=m].index
        return pd.get_dummies(s.where(s.isin(keep),'other'),drop_first=True,dtype=float)
    ok=(d.server_height>0)&(d.server_width>0)
    cols='topics cover_len X2 past_like past_show past_n age'.split()+(['exposure'] if control else [])
    z=pd.concat([dum(d.first_level_category_id,20),dum(d.upload_type,None,int(len(d)*.01)),dum(d.music_type),pd.DataFrame(dict(vert=(d.server_height>d.server_width).astype(float),pix=np.log((d.server_height*d.server_width).where(ok)).fillna(13.7),miss=(~ok).astype(float))),d[cols].apply(lambda s:s.fillna(s.median()))],axis=1).to_numpy(float)
    z-=z.mean(0)
    z=z[:,z.std(0)>0]
    return z/z.std(0)
def boot(X,y,c,p,i,j,ratio):
    # The first p columns are the baseline. Both models share creator weights.
    g=k.groups(c)
    G=g.max()+1
    order=np.argsort(g)
    ends=np.r_[0,np.cumsum(np.bincount(g))]
    a,b=np.triu_indices(X.shape[1]+1)
    packed=np.empty((G,len(a)))
    for l in range(G):
        h=order[ends[l]:ends[l+1]]
        z=np.column_stack((X[h],y[h]))
        packed[l]=(z.T@z)[a,b]
    rng=k.rng(seed)
    weights=np.array([np.bincount(rng.integers(G,size=G),minlength=G) for _ in range(500)],float)
    diffs=[]
    mat=np.empty((X.shape[1]+1,)*2)
    for row in weights@packed:
        mat[a,b]=mat[b,a]=row
        def one(n):
            beta=np.linalg.pinv(mat[:n,:n],hermitian=True,rcond=1e-15 if ratio else 1e-12)@mat[:n,-1]
            return beta[i]-beta[j]
        d,e=one(p),one(X.shape[1])
        diffs.append(1-e/d if ratio else d-e)
    assert np.isfinite(diffs).all()
    return dict(seed=seed,draws=diffs,ci=np.quantile(diffs,[.025,.975]))
