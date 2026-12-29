import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]))
import os,sys,json,time
sys.dont_write_bytecode=True
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[v]='1'
import importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent; FROZEN=HERE.parent/'formal'/'code'
sys.path.insert(0,str(FROZEN))
import cf2l,cases,cf2l.core as core
sys.path[:]=[p for p in sys.path if Path(p).resolve()!=FROZEN]
import numpy as np,psutil,fast
from scipy.special import ndtr
assert Path(cf2l.__file__).resolve().parent==FROZEN.parents[2]/'cf2l' and Path(fast.__file__).resolve()==HERE/'fast.py'
spec=importlib.util.spec_from_file_location('cf2l.corrected',HERE.parents[1]/'cf2l'/'baselines.py')
fixed=importlib.util.module_from_spec(spec); spec.loader.exec_module(fixed)
OUT=HERE/'results'/'rows'
def make(case,n,G,rng):
    if case=='V1': return cases.make(case,n,G,rng)
    cl=np.repeat(np.arange(G),n//G+(np.arange(G)<n%G)); u=rng.normal(0,.3,G); idx=np.arange(10)
    z=rng.normal(size=(n,10))@np.linalg.cholesky(.3**abs(np.subtract.outer(idx,idx))).T
    a,b,c,d,e,f,h,j=z.T[:8]
    hidden=rng.normal(size=n); w=.6*a+.4*b+.3*c+.4*hidden+rng.normal(0,.6,n)
    m=.5*a+.5*e-.5*f+.3*j-.3*(hidden**2-1); s=(w-w.mean())/w.std()
    return m+u[cl]+rng.normal(size=n),ndtr(s),z,cl
JOBS=[('A','V1',5000,i,[20270420,3,1,i]) for i in range(100)]+[('C','V1L',5000,i,[20270430,2,i]) for i in range(200)]\
    +[('D','V1L',20000,i,[20270430,3,i]) for i in range(100)]+[('B','V1',20000,i,[20270430,1,i]) for i in range(200)]
def one(job):
    g,case,n,i,seed=job; p=OUT/f'{g}_{i:04}.json'
    if p.exists(): return
    t0=time.perf_counter(); fast.cache.clear(); args=make(case,n,100,np.random.default_rng(seed)); res={}
    orig=core.choose_models; memo={}
    def choose(data,f,rng,learner):
        if learner!='cv': return orig(data,f,rng,learner)
        k=(data[-1].tobytes(),f.tobytes())
        if k not in memo: memo[k]=orig(data,f,rng,learner)
        return memo[k]
    core.choose_models=choose
    try:
        for l in ('cv','linear'):
            for name,rg in (('narrow',(.2,.8)),('wide','auto')):
                r=cf2l.inverted_u_test(*args,learner=l,n_splits=5,seed=seed+[1],cut_range=rg)
                res[l+'_'+name]=dict(p=r['p'],verdict=r['verdict'],r2=r['r2_x'],splits=[dict(cut=s.get('test_cut',s.get('cut')),p=s['p'],learners=s.get('learners'),**{a:{k:s[a].get(k) for k in ('n','G','slope','se','t')} for a in ('left','right')}) for s in r['splits']])
    finally: core.choose_models=orig
    v=fixed.two_lines(*args); res['two_lines']=dict(hit=bool(v['hit']),cut=float(v['cut']),t=[float(x) for x in v['t']])
    row=dict(group=g,case=case,n=n,i=i,seed=seed,methods=res,seconds=time.perf_counter()-t0)
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(row,default=float),'utf8'); tmp.replace(p); print(p.name,round(row['seconds'],1),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        for i,_ in enumerate(pool.map(one,JOBS)):
            if i%100==0:print(i,flush=True)
