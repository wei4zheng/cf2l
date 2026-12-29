import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/within.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
from data import *
from numba import njit

class Halt(Exception):pass

@njit(cache=True)
def varying(x,g):
    first=np.full(g.max()+1,-1)
    for i,t in enumerate(g):
        if first[t]<0:first[t]=i
        elif x[first[t]]!=x[i]:return True
    return False

@njit(cache=True)
def sweep(z,cut,a,counts,two):
    # Rows are sorted by the last effect. Each block can be centered
    # immediately after subtracting the first effect's current means.
    n,p=z.shape
    means=np.zeros((len(counts),p))
    if two:
        for i in range(n):
            for j in range(p):means[a[i],j]+=z[i,j]
        for t in range(len(counts)):
            for j in range(p):means[t,j]/=counts[t]
    tmp=np.empty(p)
    sums=np.empty_like(means)
    for step in range(1,501):
        sums.fill(0.)
        err=0.
        for t in range(len(cut)-1):
            l,r=cut[t],cut[t+1]
            tmp.fill(0.)
            for i in range(l,r):
                if two:
                    for j in range(p):z[i,j]-=means[a[i],j]
                for j in range(p):tmp[j]+=z[i,j]
            for j in range(p):tmp[j]/=r-l
            for i in range(l,r):
                for j in range(p):z[i,j]-=tmp[j]
                if two:
                    for j in range(p):sums[a[i],j]+=z[i,j]
            tmp.fill(0.)
            for i in range(l,r):
                for j in range(p):tmp[j]+=z[i,j]
            for j in range(p):err=max(err,abs(tmp[j])/(r-l))
        if two:
            for t in range(len(counts)):
                for j in range(p):
                    means[t,j]=sums[t,j]/counts[t]
                    err=max(err,abs(means[t,j]))
        if err<1e-8:return step,err
    return 500,err

def ids(x):return pd.factorize(x,sort=False)[0].astype('int32')
def prune(data,model,i):
    D,u,v=data[:3]
    arrays={'K0':[], 'K2':[D.auth], 'K3':[u,D.auth], 'P2':[u,v]}.get(model,[u])
    groups=[ids(x[i]) for x in arrays]
    while groups:
        n=len(i)
        for gidx in range(len(groups)):
            g=groups[gidx]
            keep=np.bincount(g)[g]>1
            if not keep.all():
                i=i[keep]
                groups=[q[keep] for q in groups]
        if len(i)==n:break
    if groups and len(i):
        order=np.argsort(groups[-1],kind='stable')
        i=i[order]
        groups=[ids(g[order]) for g in groups]
    return i,groups

def columns(data,model,i):
    D,u,v,Y,nr,caps,keys=data
    group=D.bin[i]
    if model in ('P1','P2'):
        s=i>=nr
        for j in range(1,10):yield 'Sx'+str(j+1),s&(group==j)
        yield 'S',s
    for j in range(1,10):yield 'bin'+str(j+1),group==j
    names=iter(D.meta['columns'])
    for ix,part in D.parts:
        take=ix[i]
        for x in part:yield next(names),x[take]

def within(data,model,i,groups,meta,raw=False):
    Y=data[3]
    names=[];absorbed=[]
    n=len(i)
    z=np.empty((n,20+len(data[0].meta['columns'])+Y.shape[1]))
    for name,x in columns(data,model,i):
        if all(varying(x,g) for g in groups):
            z[:,len(names)]=x
            names.append(name)
        else:absorbed.append(name)
    p=len(names)
    z=z[:,:p+Y.shape[1]]
    z[:,p:]=Y[i]
    original=z.copy() if raw else None
    z-=z.mean(0)
    before=np.einsum('ij,ij->j',z,z)[:p]
    cut=np.r_[0,np.bincount(groups[-1]).cumsum()]
    a=groups[0]
    counts=np.bincount(a) if len(groups)==2 else np.ones(1,dtype='int64')
    start=time.perf_counter()
    rounds,err=sweep(z,cut,a,counts,len(groups)==2)
    seconds=time.perf_counter()-start
    after=np.einsum('ij,ij->j',z,z)[:p]
    keep=after>=before*1e-10
    dropped=[x for x,t in zip(names,keep) if not t]
    names=[x for x,t in zip(names,keep) if t]
    target='Sx' if model in ('P1','P2') else 'bin'
    if names[:9]!=[target+str(j) for j in range(2,11)]:
        raise Halt(f'{model} target column absorbed {absorbed} {dropped}')
    if dropped:
        use=np.r_[keep,np.ones(Y.shape[1],bool)]
        z=np.ascontiguousarray(z[:,use])
        if raw:original=original[:,use]
    meta.update(rounds=rounds,max_mean=err,status='converged' if err<1e-8 else 'not_converged',absorbed=absorbed,dropped=dropped,columns=names)
    return z,original,seconds

def halves_list(c):
    unique,inv=np.unique(c,return_inverse=True)
    gen=k.rng(20270401)
    for j in range(1,51):
        mask=np.zeros(len(unique),bool)
        mask[gen.permutation(len(unique))[:len(unique)//2]]=True
        yield j,mask[inv.ravel()]

def indexes(data,model):
    nr=data[4];n=len(data[1])
    return np.arange(nr if model.startswith('K') or model=='PS' else 0,nr if model=='PR' else n,dtype='int32')
