"""Bootstrap fit coefficients and mode differences by creator."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'boot.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Bootstrap fit coefficients and mode differences by creator.\nUsage: python boot.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache2', 'results2']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from base import *
import time
def dates():
    folder=W.parents[1]/'data/KuaiRand/Pure/KuaiRand-Pure/data'
    vids=pd.unique(v)
    start=0
    for src in ['random','standard']:
        for path in sorted(folder.glob('log_'+src+'*csv')):
            for d in pd.read_csv(path,usecols=['tab','date','user_id','video_id','is_click','long_view','is_like','is_profile_enter'],chunksize=200000):
                q=d[(d.tab==1)&d.video_id.isin(vids)]
                end=start+len(q)
                t=slice(start,end)
                assert np.array_equal(u[t],q.user_id) and np.array_equal(v[t],q.video_id)
                assert np.array_equal(Y[t][:,[0,1,3,5]],q[['is_click','long_view','is_like','is_profile_enter']].values)
                assert np.array_equal(q.date.between(20220422,20220508),(np.arange(start,end)<n)|(np.arange(start,end)>=S[0]))
                start=end
        assert start==(n if src=='random' else len(u))
    print('date verified',len(R),len(S),flush=True)
def bootstrap():
    start=time.time()
    rng=np.random.default_rng(20270803)
    r=R[np.isfinite(M[R])]
    counts,sums=cells()
    draws=[]
    for j in range(300):
        freq=np.bincount(rng.integers(B,size=B),minlength=B)
        i,a,b=prune(np.repeat(r,freq[author[r]]))
        z=taste(i)
        step,err,_=project(z,a,b)
        x=z[:,:10]
        gram=x.T@x
        assert np.linalg.matrix_rank(gram)==10
        beta=np.linalg.solve(gram,x.T@z[:,10])*100
        N=freq@counts
        assert N.min()>0
        means=(freq@sums)/N
        draws.append(dict(beta=beta,delta=means[10:]-means[:10],n=len(i),n_cap=N.sum(),step=step,error=err))
        if j==0 or (j+1)%25==0:
            print(tag,j+1,time.time()-start,flush=True)
            save(C/(tag+'boot.json'),draws)
        del z,x
    old=read(W/('results_smoke' if smoke else 'results')/'bootstrap.json')
    np.testing.assert_allclose([d['beta'] for d in draws],[d['beta'] for d in old],rtol=0,atol=1e-7)
    print('matched original bootstrap beta',flush=True)
if __name__=='__main__':
    assert abs(read(C/'fullcheck.json')['O1']['value']-10.58)<.01
    dates()
    bootstrap()
