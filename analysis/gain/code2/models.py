"""Estimate gains and fit contrasts in the common period."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'models.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate gains and fit contrasts in the common period.\nUsage: python models.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache2', 'results2']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from check import *
from scipy.sparse.csgraph import connected_components
E=np.eye(10)
names=['O1','G1','G3','G5']
def holm(items):
    last=0
    for j,t in enumerate(sorted(items,key=lambda a:a['p'])):
        last=max(last,min(1.,t['p']*(len(items)-j)))
        t.update(holm=last,passed=bool(last<.025 and t['diff']>0))
def test(b,V,G,w):
    diff=w@b
    se=np.sqrt(w@V@w)
    assert se>0
    return dict(diff=diff,se=se,t=diff/se,p=stdtr(G-1,-diff/se))
def pair(b,V,G):
    q=[test(b,V,G,E[4:7].mean(0)-E[k]) for k in [0,9]]
    holm(q)
    return q
def fit(z,k,c,rank):
    x=z[:,:k]
    y=z[:,k:]
    gram=x.T@x
    assert np.linalg.matrix_rank(gram)==k
    inv=np.linalg.inv(gram)
    coeff=inv@(x.T@y)
    H=incidence(c)
    G=H.shape[0]
    scale=G/(G-1)*(len(x)-1)/(len(x)-rank-k)
    for b,res in zip(coeff.T,(y-x@coeff).T):
        score=(H@(x*res[:,None]))@inv
        yield b*100,score.T@score*(10000*scale)
def within(i,l1=False):
    rows,a,b=prune(i)
    z=taste(rows) if l1 else pdesign(rows,[0,1,3,5])
    steps,err,graph=project(z,a,b)
    nc=connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
    rank=sum(graph.shape)-nc
    c=a if l1 else pd.factorize(author[rows])[0]
    meta=dict(before=len(i),R=sum_count(i),S=len(i)-sum_count(i),videos_before=len(pd.unique(v[i])),N=len(rows),removed=len(i)-len(rows),users=graph.shape[0],videos=graph.shape[1],authors=len(pd.unique(author[rows])),G=c.max()+1,rankFE=rank,steps=steps,error=err)
    return rows,z,c,rank,meta
def sum_count(i):return np.count_nonzero(i<n)
def gains(i):
    rows,z,c,rank,meta=within(i)
    out={}
    group=binid[i]+10*(i>=n)
    counts=np.bincount(group)
    assert len(counts)==20 and counts.min()>0
    for key,col,(b,V) in zip(names,[0,1,3,5],fit(z,13,c,rank)):
        b=np.r_[0.,b[:9]]
        V=np.pad(V[:9,:9],((1,0),(1,0)))
        avg=np.bincount(group,Y[i,col])/counts
        out[key]=dict(beta=b,se=np.sqrt(V.diagonal()),cov=V,peak=b.argmax()+1,R=avg[:10]*100,S=avg[10:]*100,ratio=[s/r if r else None for r,s in zip(avg[:10],avg[10:])])
        for t,j,k in [('six1',5,0),('six10',5,9),('low',0,9)]:
            out[key][t]=test(b,V,meta['G'],E[j]-E[k])
    for t in ['six1','six10','low']:holm([r[t] for r in out.values()])
    for r in out.values():
        if r['six1']['passed']:r['rule']='rise_then_fall' if r['six10']['passed'] else 'rise, no_fall'
        else:r['rule']='fall_only' if r['low']['passed'] else 'undetermined'
    print(meta,[(key,t['rule'],t['beta'][5]) for key,t in out.items()],flush=True)
    return dict(meta=meta,results=out,counts=counts)
def algorithm():
    i,z,c,rank,meta=within(S[np.isfinite(M[S])],True)
    G=meta['G']
    b,V=next(fit(z,10,c,rank))
    bp,vp=next(fit(np.c_[z[:,:10].sum(1),z[:,10]],1,c,rank))
    N=np.bincount(binid[i])
    avg=np.bincount(binid[i],Y[i,0])/N*100
    w=np.arange(10)-4.5
    return dict(meta=meta,N=N,mean=avg,beta=b,se=np.sqrt(V.diagonal()),cov=V,pool=bp[0],pool_se=np.sqrt(vp[0,0]),t=bp[0]/np.sqrt(vp[0,0]),pair=pair(b,V,G),trend=test(b,V,G,w/(w@w)),relative=b/avg,relative_pair=pair(b/avg,V/np.outer(avg,avg),G))
def accuracy():
    count,total=cells()
    N=count.sum(0)
    G=np.count_nonzero(count.sum(1))
    avg=total.sum(0)/N
    scores=(total-count*avg)/N
    s=scores[:,10:]-scores[:,:10]
    V=s.T@s*(G/(G-1)*(N.sum()-1)/(N.sum()-20))
    b=avg[10:]-avg[:10]
    return dict(N=N,n=N.sum(),G=G,R=avg[:10],S=avg[10:],beta=b,cov=V,se=np.sqrt(V.diagonal()),pair=pair(b,V,G))
def main():
    assert abs(read(C/'fullcheck.json')['O1']['value']-10.58)<.01
    both=np.intersect1d(v[R],v[S])
    r=R[np.isin(v[R],both)]
    s=S[np.isin(v[S],both)]
    assert len(s)==len(S)
    out=dict(check=read(C/(tag+'check.json')),bins=ap['bins'],sample=dict(R=n,S=len(S),excluded=S[0]-n,videos=len(both),R_both=len(r),S_both=len(s),cap_seed=20270401,bootstrap_seed=20270803,authors=B),L1=ap['L1'],L2=accuracy(),algorithm=algorithm())
    out['all']=gains(np.r_[r,s])
    out['cap']=gains(np.r_[cap(r),cap(s)])
    save(C/(tag+'models.json'),out)
if __name__=='__main__':main()
