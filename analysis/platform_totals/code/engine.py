import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python engine.py    Load monthly analysis utilities for main.py.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoding import *
from scipy.special import stdtr
from scipy.stats import norm

def finish(peaks,gaps,errors,df,h):
    peaks=np.array(peaks)
    se=np.array(errors)
    same=peaks[...,None]==np.array([0,h-1])
    stat=np.divide(gaps,se,out=np.zeros_like(gaps),where=se>0)
    ps=np.where(same,1.,stdtr(df,-stat))
    p=np.minimum(1.,2*np.median(ps,axis=-2))
    labels=['undetermined','rise_only','fall_only','rise_then_fall']
    mde=[]
    for j,end in enumerate([0,h-1]):
        v=se[peaks!=end,j]
        mde.append((norm.ppf(.95)+norm.ppf(.8))*np.median(v) if len(v) else None)
    return dict(p_first=p[0],p_last=p[1],hit=(p<.05).all(),shape=labels[int(p[0]<.05)+2*int(p[1]<.05)],mde=mde,peaks=peaks+1,se=errors)
def shape(X,y,c,h=10):
    a=np.unique(c)
    gen=k.rng(20270401)
    peaks=[]; gaps=[]; errors=[]
    for j in range(50):
        train=np.isin(c,gen.permutation(a)[:len(a)//2])
        for m in (train,~train):
            if (X[m,:h].sum(0)==0).any():raise ValueError('empty group')
        def side(m):return k.fit(X[m],y[m],c[m],k=h)
        peak=side(train)[0].argmax()
        b,s=side(~train)
        peaks.append(peak)
        gaps.append(b[peak]-b[[0,h-1]])
        errors.append(np.linalg.norm(s[:,[peak]]-s[:,[0,h-1]],axis=0))
    return finish(peaks,gaps,errors,len(s)-1,h)

def chunks_by(c,size=50000):
    i=np.argsort(c,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(c[i]))+1,len(i)]
    start=0
    while start<len(cuts)-1:
        end=max(start+1,np.searchsorted(cuts,cuts[start]+size,side='right')-1)
        yield start,i[cuts[start]:cuts[end]],cuts[start:end]-cuts[start]
        start=end
def moments(matrix,Y,c):
    G=len(np.unique(c))
    p=matrix(slice(0,1)).shape[1]
    xx=np.empty((G,p,p))
    xy=np.empty((G,p,Y.shape[1]))
    for start,i,cut in chunks_by(c):
        X=matrix(i)
        y=Y[i]
        for j,(lo,hi) in enumerate(zip(cut,np.r_[cut[1:],len(i)]),start):
            x=X[lo:hi]
            xx[j]=x.T@x
            xy[j]=x.T@y[lo:hi]
    return xx,xy
def solve(xx,xy,h):
    gram=xx.sum(0)
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-12)
    b=inv@xy.sum(0)
    n=int(np.trace(gram[:h,:h]))
    G=len(xx)
    H=np.c_[np.eye(h),np.tile(gram[:h,h:].sum(0)/max(1,n),(h,1))]
    scale=np.sqrt(G/(G-1)*(n-1)/(n-rank)) if G>1 and n>rank else np.nan
    return b,inv,H,scale,rank
def influence(xx,xy,b,inv,scale):
    return np.transpose(xy-xx@b,(2,0,1))@inv*scale
def halves(xx,xy,h):
    gen=k.rng(20270401)
    G=len(xx)
    store=[([],[],[]) for _ in range(xy.shape[-1])]
    bad=[]
    for step in range(1,51):
        train=np.zeros(G,bool)
        train[gen.permutation(G)[:G//2]]=True
        for m,part in [(train,'selection'),(~train,'test')]:
            empty=np.flatnonzero(np.diag(xx[m].sum(0))[:h]==0)+1
            if len(empty):bad.append(dict(split=step,side=part,groups=empty))
        if bad:continue
        peaks=solve(xx[train],xy[train],h)[0][:h].argmax(0)
        X,Y=xx[~train],xy[~train]
        b,inv,H,scale,rank=solve(X,Y,h)
        if not np.isfinite(scale):return [dict(shape='insufficient degrees of freedom',split=step)]*len(store)
        inf=influence(X,Y,b,inv,scale)
        for j,(peak,(p,g,e)) in enumerate(zip(peaks,store)):
            p.append(peak)
            g.append(b[peak,j]-b[[0,h-1],j])
            s=inf[j]
            e.append(np.linalg.norm(s[:,[peak]]-s[:,[0,h-1]],axis=0))
    if bad:return [dict(shape='empty group',empty=bad)]*len(store)
    return [finish(*q,len(X)-1,h) for q in store]
def score_se(matrix,Y,c,b,inv,H,rank):
    G=len(np.unique(c))
    if G<=1 or len(c)<=rank:return None
    ss=np.zeros((Y.shape[1],len(H)))
    for _,i,cut in chunks_by(c):
        x=matrix(i)
        e=Y[i]-x@b
        for j in range(Y.shape[1]):
            scores=np.add.reduceat(x*e[:,j,None],cut,axis=0)
            ss[j]+=np.sum((scores@inv@H.T)**2,axis=0)
    return np.sqrt(ss*G/(G-1)*(len(c)-1)/(len(c)-rank))
def compute(D,idx,Y,c,h,alt=None,rawonly=False):
    def matrix(i):return D.matrix(idx[i],h)
    def raw(i):return np.eye(h)[D.bin[idx[i]]]
    n=len(c)
    rec=[dict(n=n,G=len(np.unique(c)),**D.meta,shape_seed=20270401,cap_seed=20270401) for _ in Y.T]
    for f in [raw,matrix]:
        xx,xy=moments(f,Y,c)
        b,inv,H,scale,rank=solve(xx,xy,h)
        empty=np.flatnonzero(np.diag(xx.sum(0))[:h]==0)+1
        se=np.linalg.norm(influence(xx,xy,b,inv,scale)@H.T,axis=1)
        other=score_se(f,Y,alt,b,inv,H,rank) if alt is not None else None
        if f==matrix:
            if len(empty):sh=[dict(shape='empty group',empty=[dict(split=0,side='full sample',groups=empty)])]*len(rec)
            else:sh=halves(xx,xy,h)
        for j,r in enumerate(rec):
            def clean(v):return [x if i+1 not in empty and np.isfinite(x) else None for i,x in enumerate(v)]
            a=dict(mean=clean(H@b[:,j]),se=clean(se[j]),counts=np.diag(xx.sum(0))[:h].astype(int))
            if other is not None:a['author_se']=clean(other[j])
            if f==raw:r['raw']=a
            else:
                r.update(rank=rank,p=len(b),full_rank=rank==len(b),test=sh[j])
                if not len(empty):r.update(**a,peak=b[:h,j].argmax()+1,beta=b[:,j])
        if rawonly:break
    return rec

