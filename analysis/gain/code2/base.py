"""Load the common-period design and construct the exposure cells."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'base.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Load the common-period design and construct the exposure cells.\nUsage: python base.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache2', 'results2']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import os,sys,json,pickle
from pathlib import Path
sys.dont_write_bytecode=True
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='1'
W=Path(__file__).resolve().parents[1]
C=W/'cache2'
O=W/'results2'
os.environ['TMP']=os.environ['TEMP']=str(C)
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import stdtr
from threadpoolctl import threadpool_limits,threadpool_info
limits=threadpool_limits(1)
assert all(p['num_threads']==1 for p in threadpool_info())
def read(path):return json.loads(path.read_text('utf-8-sig'))
def save(path,r):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False,indent=2),'utf8')
    tmp.replace(path)
class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)
smoke='--smoke' in sys.argv
tag='smoke' if smoke else 'full'
with (W.parent/'fixed_effects/cache'/('results_smokePall.pkl' if smoke else 'resultsPall.pkl')).open('rb') as stream:
    D,u,v,y,n,_,_=Loader(stream).load()
inputs,info=pd.read_pickle(W/'cache'/f'inputs{smoke}.pkl')
Y,M=inputs['all']
assert np.array_equal(Y[:,0],y[:,0])
del y
A,author=np.unique(D.auth,return_inverse=True)
author=author.ravel()
B=len(A)
binid=D.bin
ap=read(W/('results_smoke' if smoke else 'results')/'results.json')
R=np.arange(n)
S=np.arange(n+info['all']['base_overlap_S'],len(u))
def cap(i):
    return pd.DataFrame(dict(video_id=v[i],row=i)).sample(frac=1,random_state=20270401).groupby('video_id',sort=False).head(20).row.to_numpy()
def cells():
    r=cap(R)
    assert np.array_equal(M[r],inputs['cap'][1][:len(r)],equal_nan=True)
    j=np.r_[r,cap(S)]
    j=j[np.isfinite(M[j])]
    ix=20*author[j]+binid[j]+10*(j>=n)
    return tuple(np.bincount(ix,weights=w,minlength=B*20).reshape(B,20) for w in (None,M[j]))
def prune(i):
    a,b=D.parts[1][0],D.parts[0][0]
    while True:
        count=len(i)
        for ids in (a,b):
            j=ids[i]
            i=i[np.bincount(j)[j]>1]
        if count==len(i):break
    return i,*(pd.factorize(ids[i])[0].astype('int32') for ids in (a,b))
def taste(i):
    z=np.zeros((len(i),11))
    z[np.arange(len(i)),binid[i]]=M[i]
    z[:,10]=Y[i,0]
    return z
def incidence(a):
    return sparse.csr_matrix((np.ones(len(a)),(a,np.arange(len(a),dtype='int32'))))
def project(z,a,b):

    U,V=incidence(a),incidence(b)
    cross=U@V.T
    back=cross.T.tocsr()
    nu,nv=np.diff(U.indptr)[:,None],np.diff(V.indptr)[:,None]
    us,vs=U@z,V@z
    x=us/nu
    for step in range(1,501):
        y=(vs-back@x)/nv
        change=(us-cross@y)/nu-x
        err=np.abs(change).max()
        if err<1e-8:break
        x+=change
    else:raise ArithmeticError(err)
    for l in range(0,len(a),50000):
        j=slice(l,l+50000)
        z[j]-=x[a[j]]+y[b[j]]
    return step,err,cross
if __name__=='__main__':
    print(info,D.meta,len(S),B,ap['L1']['beta'],flush=True)
    print([t.shape for t in cells()])
