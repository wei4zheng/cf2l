import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python benchmark.py    Verify the common-period gain estimates.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os,sys
from pathlib import Path
home=Path(__file__).resolve().parents[1]
cache=home/'cache'
out=home/'results'
root=home.parent
for key in 'TMP TEMP TMPDIR NUMBA_CACHE_DIR'.split():os.environ[key]=str(cache)
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='1'
src=root/'gain/code2'
cache.mkdir(exist_ok=True)
out.mkdir(exist_ok=True)
sys.path.insert(0,str(src))
from models import *
limits=threadpool_limits(1)
ref=read(W/'results2/results.json')
r=R[np.isin(v[R],pd.unique(v[S]))]
both=np.r_[r,S]
def gate():
    i,z,c,rank,m=within(both)
    b,V=next(fit(z,13,c,rank))
    b=np.r_[0,b[:9]]
    V=np.pad(V[:9,:9],((1,0),(1,0)))
    a=ref['all']['results']['O1']
    tests=[test(b,V,m['G'],E[5]-E[j]) for j in (0,9)]
    d=max(np.max(abs(b-a['beta'])),np.max(abs(np.sqrt(V.diagonal())-a['se'])),*(abs(t[k]-a[h][k]) for t,h in zip(tests,['six1','six10']) for k in ('diff','se')))
    print(m,b,tests,d,flush=True)
    assert (m['before'],m['N'],m['removed'])==(1073405,1073392,13) and d<=.001
    save(cache/'gate.json',dict(meta=m,beta=b,se=np.sqrt(V.diagonal()),tests=tests,max_error=d))
if __name__=='__main__':gate()
else:assert read(cache/'gate.json')['max_error']<=.001