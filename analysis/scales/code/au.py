"""Estimate the linear, logit and video-weighted specifications."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'au.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate the linear, logit and video-weighted specifications.\nUsage: python au.py smoke | full')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import sys,os,json
from pathlib import Path
W=Path(__file__).resolve().parents[1]
C=W/'cache'
tag=sys.argv[1]
assert tag in ('smoke','full')
smoke=tag=='smoke'
from rules import *
import pandas as pd
from scipy import sparse
from scipy.special import logit,expit
sys.path.insert(0,str(W.parent/'fixed_effects/code'))
import data
os.environ['NUMBA_CACHE_DIR']=str(C/'numba')
data.O=data.W/('results_smoke' if smoke else 'results')
assert (data.C/(data.O.name+'Pall.pkl')).is_file()
D,u,v,Y,n,_,_=data.dataset('P','all')
y=Y[:,0].astype(float)
k=D.bin
assert not smoke or len(np.unique(D.auth))==300
P=W.parents[1]/'data/KuaiRand/Pure/KuaiRand-Pure/data'
def logs():
    dates=[]
    for name in ('random','standard'):
        for path in sorted(P.glob('log_'+name+'*.csv')):
            for t in pd.read_csv(path,usecols='tab user_id video_id is_click date'.split(),chunksize=200000):
                dates.append(t[(t.tab==1)&t.video_id.isin(vids)])
    z=pd.concat(dates,ignore_index=True)
    for c,x in zip(['user_id','video_id','is_click'],[u,v,y]):
        np.testing.assert_array_equal(z[c],x)
    return z.date.to_numpy()
def l1():
    inputs,info=pd.read_pickle(W.parent/'gain/cache'/f'inputs{smoke}.pkl')
    yy,m=inputs['all']
    np.testing.assert_array_equal(yy[:,0],y)
    i=np.flatnonzero(np.isfinite(m[:n]))
    valid=len(i)
    while True:
        old=len(i)
        for a in [u,v]:
            g=pd.factorize(a[i])[0]
            i=i[np.bincount(g)[g]>1]
        if old==len(i):break
    groups=[pd.factorize(a[i])[0] for a in (u,v)]
    operators=[]
    for g in groups:
        mat=sparse.csr_matrix((np.ones(len(i)),(g,np.arange(len(i)))))
        operators.append(sparse.diags(1/np.bincount(g))@mat)
    z=np.column_stack([np.eye(10)[k[i]]*m[i,None],y[i]])
    for step in range(500):
        for g,T in zip(groups,operators):z-=(T@z)[g]
        if max(abs(T@z).max() for T in operators)<1e-8:break
    else:raise ArithmeticError('L1not_converged')
    X=z[:,:10]
    beta=np.linalg.solve(X.T@X,X.T@z[:,10])*100
    N=np.bincount(k[i])
    rate=100*np.bincount(k[i],y[i])/N
    return dict(beta=beta,N=N,rate=rate,relative=beta/rate,valid=valid,n=len(i),videos=len(np.unique(v[i])),G=len(np.unique(u[i])),passed=None if smoke else gate(beta)),i,m[i]
def fit(X,i,logistic):
    t=y[i]
    b=np.zeros(X.shape[1])
    for step in range(100):
        p=expit(X@b) if logistic else X@b
        w=p*(1-p) if logistic else np.ones(len(i))
        H=(X.T@X.multiply(w[:,None])).toarray()
        delta=np.linalg.solve(H,X.T@(t-p))
        if abs(delta).max()<1e-10:break
        b+=delta
    else:raise ArithmeticError('regression_failed')
    g=pd.factorize(u[i])[0]
    G=g.max()+1
    score=sparse.csr_matrix((t-p,(g,np.arange(len(i)))))@X
    J=np.linalg.inv(H)[:,10:20]
    influence=score@J
    V=influence.T@influence*G/(G-1)*(len(i)-1)/(len(i)-len(b))
    B=b[10:20]
    if not logistic:B,V=B*100,V*10000
    res=dict(b=B,se=np.sqrt(V.diagonal()),cov=V,tests=k2(B,V,G),iterations=step+1)
    if logistic:res['ame']=100*B*np.bincount(k[i],w)/np.bincount(k[i])
    return res
def models(i,m):
    base=pd.read_csv(P/'log_standard_4_08_to_4_21_pure.csv',usecols=['tab','user_id','is_click'])
    r=base[base.tab==1].groupby('user_id').is_click.agg(['sum','size'])
    A=logit(((r['sum']+2)/(r['size']+10)).reindex(u[i]).to_numpy())
    idx=pd.factorize(v[:n])[0]
    Q=logit((np.bincount(idx,y[:n])[idx[i]]-y[i]+2)/(np.bincount(idx)[idx[i]]-1+10))
    def indicators(ids):return sparse.csr_matrix((np.ones(len(i)),(np.arange(len(i)),ids)))
    B=indicators(k[i].astype(int))
    days=indicators(np.unique(date[i],return_inverse=True)[1].ravel())
    X=sparse.hstack([B,B.multiply(m[:,None]),np.column_stack([A,Q]),days[:,1:]],format='csr')
    assert np.isfinite(X.data).all()
    return {name:fit(X,i,name=='LL') for name in ['LL','LP']}
def gain():
    rows=np.flatnonzero((date>=20220422)&(date<=20220508))
    frame=pd.DataFrame(dict(video=v[rows],author=D.auth[rows],group=k[rows],r=rows<n,y=y[rows]))
    tab=frame.groupby(['video','author','group','r']).y.agg(['size','sum']).unstack().dropna()
    nr,na=tab['size'][True].values,tab['size'][False].values
    cr,ca=tab['sum'][True].values,tab['sum'][False].values
    w=nr*na/(nr+na)
    g=tab.index.get_level_values('group').to_numpy(int)
    authors,j=np.unique(tab.index.get_level_values('author'),return_inverse=True)
    G=len(authors)
    def sums(x):return np.bincount(g,x,minlength=10)
    def measures(r,a):return np.array([100*(a-r),a/r,logit(a)-logit(r)])
    def weighted(freq):
        z=w*freq[j]
        r,a=[sums(z*x)/sums(z) for x in [cr/nr,ca/na]]
        return r,a,measures(r,a)
    r,a,b=weighted(np.ones(G))
    rng=np.random.default_rng(SEED)
    draws=np.array([weighted(np.bincount(rng.integers(G,size=G),minlength=G))[2] for _ in range(REPS)])
    def diff(x):return x[...,5,None]-x[...,[0,9]]
    ci=interval(diff(draws))
    ru,au=sums(cr)/sums(nr),sums(ca)/sums(na)
    return dict(G=G,videos=len(tab),nv=sums(None),nr=sums(nr).astype(int),na=sums(na).astype(int),r=r,a=a,b=b,ci=interval(draws),diff=diff(b),dci=ci,rule=gs(ci),ru=ru,au=au,plain=measures(ru,au),seed=SEED,reps=REPS)
raw=json.loads((C/f'raw_{tag}.json').read_text('utf8'))
res=dict(raw=raw,original=ORIG,S0=None if smoke else s0(raw['values']),reference=REF)
res['L1'],i,m=l1()
print(tag,'L1',res['L1']['passed'],flush=True)
def save():
    out=C/'smoke.json' if smoke else W/'results/results.json'
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(res,default=lambda x:x.tolist(),ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    tmp.replace(out)
if res['L1']['passed'] is False:
    save()
    raise ArithmeticError('L1replication_failed')
vids=np.unique(v)
date=logs()
res.update(models(i,m))
res['GS']=gain()
save()
print(tag,'OK')
