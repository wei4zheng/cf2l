import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/fit.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
from within import *
from scipy import sparse
from scipy.sparse.linalg import splu

@njit(cache=True)
def root(parent,x):
    while x!=parent[x]:
        parent[x]=parent[parent[x]]
        x=parent[x]
    return x

@njit(cache=True)
def components(a,b):
    m=a.max()+1
    parent=np.arange(m+b.max()+1)
    for i in range(len(a)):
        x=root(parent,a[i]);y=root(parent,m+b[i])
        if x!=y:parent[y]=x
    for i in range(len(parent)):parent[i]=root(parent,i)
    return parent

def degrees(g):
    if len(g)==1:return int(g[0].max()+1),None
    lab=components(*g)
    refs=np.unique(lab[:g[0].max()+1],return_index=True)[1]
    return len(lab)-len(refs),refs

@njit(cache=True)
def score(x,e,c,G):
    s=np.zeros((e.shape[1],G,x.shape[1]))
    for i in range(len(x)):
        for j in range(e.shape[1]):
            for t in range(x.shape[1]):s[j,c[i],t]+=e[i,j]*x[i,t]
    return s

def regress(z,c,fe):
    n=len(z);G=int(c.max()+1)
    x,y=z[:,:-fe['ny']],z[:,-fe['ny']:]
    sd=x.std(0)
    x/=sd
    gram=x.T@x
    rank=int(np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12))
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-12)
    b=inv@(x.T@y)
    total=rank+fe['fe_rank']
    fe.update(rank=total,x_rank=rank,G=G)
    if G<=1 or n<=total:raise ArithmeticError('insufficient_df_not_estimable')
    scale=np.sqrt(G/(G-1)*(n-1)/(n-total))
    inf=score(x,y-x@b,c,G)@inv*scale/sd
    return b/sd[:,None],inf

def direct(raw,g,c,meta,refs):
    # Solve the block normal equations of [F X], F = explicit sparse dummies.
    n=len(raw);ny=meta['ny']
    blocks=[sparse.csr_matrix((np.ones(n),(np.arange(n),a)),shape=(n,int(a.max()+1))) for a in g]
    if len(g)==2:
        blocks[0]=blocks[0][:,~np.isin(np.arange(blocks[0].shape[1]),refs)]
    F=sparse.hstack(sorted(blocks,key=lambda b:-b.shape[1]),format='csr')
    assert F.shape[1]==meta['fe_rank']
    lu=splu((F.T@F).tocsc(),permc_spec='NATURAL',diag_pivot_thresh=0)
    cross=F.T@raw
    base=lu.solve(cross)
    schur=raw.T@raw-cross.T@base
    p=len(schur)-ny
    sd=np.sqrt(schur.diagonal()[:p]/n)
    gram=schur[:p,:p]/np.outer(sd,sd)
    inv=np.linalg.pinv(gram,rcond=1e-12,hermitian=True)/np.outer(sd,sd)
    b=inv@schur[:p,p:]
    coef=base[:,p:]-base[:,:p]@b
    e=raw[:,p:]-raw[:,:p]@b-F@coef
    G=meta['G']
    correction=G/(G-1)*(n-1)/(n-meta['rank'])
    se=[]
    for v in e.T:
        # Cluster scores for every dummy and slope, then apply block inverse.
        M=sparse.csr_matrix((v,(c,np.arange(n))),shape=(G,n))
        s=(M@raw[:,:p]-(M@F)@base[:,:p])@inv
        se.append(np.linalg.norm(s,axis=0)*np.sqrt(correction))
    return b,np.array(se)

def difference(b,V,j,t,df):
    if j==t:return dict(diff=0,se=0,t='not_applicable',p=1.)
    se=np.sqrt(max(0,V[j,j]+V[t,t]-2*V[j,t]))
    diff=b[j]-b[t]
    stat=diff/se if se else 0.
    return dict(diff=diff,se=se,t=stat,p=stdtr(df,-stat))

def record(meta,keys,b,s,adjusted=None):
    res={}
    for j,key in enumerate(keys):
        a=np.r_[0.,b[:9,j]]
        V=np.zeros((10,10))
        V[1:,1:]=s[j,:,:9].T@s[j,:,:9]
        peak=int(a.argmax())
        d=dict(beta=a,se=np.sqrt(V.diagonal()),cov=V,peak=peak+1)
        for t in [0,9]:
            d['peak'+str(t+1)]=difference(a,V,peak,t,meta['G']-1)
            if meta['model'] in ['P1','P2']:
                d['six'+str(t+1)]=difference(a,V,5,t,meta['G']-1)
                d['max9']=int(a[1:].argmax()+2)
        if adjusted is not None:d['mean']=adjusted[:,j]
        res[key]=d
    return dict(meta=meta,results=res)

def fit(data,model,rows,check=False):
    D,u,v,Y,nr,caps,keys=data
    i,g=prune(data,model,rows)
    meta=dict(model=model,removed=len(rows)-len(i),n=len(i),users=pd.Series(u[i]).nunique(),videos=pd.Series(v[i]).nunique(),authors=pd.Series(D.auth[i]).nunique(),ny=len(keys))
    if model in ['K2','K3'] and len(i):
        a=g[-1]
        lo=np.full(a.max()+1,10,dtype='int8');hi=np.zeros_like(lo)
        np.minimum.at(lo,a,D.bin[i]);np.maximum.at(hi,a,D.bin[i])
        count=(lo<hi)[a].sum()
        meta.update(cross_authors=(lo<hi).sum(),cross_n=count,cross_share=count/len(i))
    empty=np.flatnonzero(np.bincount(D.bin[i],minlength=10)==0)+1
    if len(empty):return dict(meta=meta,error='empty_bin_not_estimable',groups=empty)
    c=ids((u if model.startswith('K') else D.auth)[i])
    z,raw,_=within(data,model,i,g,meta,check)
    meta['fe_rank'],refs=degrees(g)
    if refs is not None:meta['components']=len(refs)
    b,s=regress(z,c,meta)
    if check:
        ref,se=direct(raw,g,c,meta,refs)
        def err(x,y):
            return np.max(np.divide(abs(x-y),abs(y),out=np.where(x==y,0.,np.inf),where=y!=0))
        meta['check']=dict(beta=err(b[:9],ref[:9]),se=err(np.linalg.norm(s,axis=1)[:,:9],se[:,:9]),all_beta=err(b,ref),all_se=err(np.linalg.norm(s,axis=1),se),n=len(i))
    return record(meta,keys,b,s)
