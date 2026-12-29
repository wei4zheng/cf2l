"""Run the two-segment tests. Set --workers to the number of worker processes."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'test_av.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Run the two-segment tests. Set --workers to the number of worker processes.\nUsage: python test_av.py [--workers N]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from pathlib import Path
import ast, os, json, sys
from concurrent.futures import ProcessPoolExecutor
W=Path(__file__).resolve().parents[1]
C=W/'cache'
O=W/'results'
S=W.parent
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
for key in ('TEMP','TMP','JOBLIB_TEMP_FOLDER','NUMBA_CACHE_DIR'):
    os.environ[key]=str(C)
sys.path[:0]=[str(S.parent),str(S/'kuai/code')]
import numpy as np
import pandas as pd
from cf2l import core
import fast
from threadpoolctl import threadpool_limits
limits=threadpool_limits(1)

source=S/'fixed_effects/code/local.py'
tree=ast.parse(source.read_text('utf-8-sig'))
tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('controls','encode')]
exec(compile(tree,str(source),'exec'))
def save(path,obj):
    t=path.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.item()),'utf8')
    t.replace(path)
def median(a):
    return float(np.median(a)) if a else None
def test(job):
    smoke,i,method=job
    v=pd.read_pickle(C/'videos.pkl')
    assert [len(v),v.author_id.nunique(),v.n_r.sum(),v.n_a.sum()]==[5465,4871,861598,211807]
    if smoke:
        ids=np.random.default_rng(20270901).choice(np.unique(v.author_id),300,replace=False)
        v=v[v.author_id.isin(ids)]
        assert v.author_id.nunique()==300
    if i==3:v=v[(v.n_a>=10)&(v.n_r>=10)]
    y=['Y1','Y2','Y3','Y1'][i]
    seed=20270901+i
    meta=dict(columns=[],dropped={})
    z=np.column_stack(encode(controls(v),np.arange(len(v)),meta)).astype(float)
    args=(v[y].to_numpy(float),v.seconds.to_numpy(float),z,v.author_id.to_numpy(float))
    q=core.inverted_u_test(*args,learner=method,n_splits=20,rngs=np.random.SeedSequence(seed).spawn(20),cut_range='auto')
    rows=q['splits']
    assert len(rows)==20
    cuts=[r['test_cut'] for r in rows if r['test_cut'] is not None]
    a=dict(sample='comparison' if i==3 else 'common_period',Y=y,learner=method,seed=seed,n=len(v),authors=v.author_id.nunique(),
           controls=meta,cut_median=median(cuts),cut_range_seconds=[min(cuts),max(cuts)] if cuts else None,**q)
    for s in ('left','right'):
        a[s+'_slope']=median([r[s]['slope'] for r in rows if r[s].get('slope') is not None])
        a[s+'_p']=min(1.,2*median([r[s].get('p',1.) for r in rows]))
    save(C/f'{"smoke" if smoke else "full"}_{i}_{method}.json',a)
    print('smoke' if smoke else 'full',i,method,a['n'],a['authors'],q['verdict'],q['reason'],flush=True)
    return a
if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    workers = parser.parse_args().workers
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for smoke in (True,False):
            rows=list(pool.map(test,[(smoke,i,l) for i in range(4) for l in ('cv','linear')]))
            if smoke:save(C/'smoke.json',rows)
    main=rows[0]
    gt='inverted_u' if main['verdict']=='inverted_u' and main['p']<.05 else 'not_supported'
    obj=dict(gain_test=gt,counts=dict(videos=5465,authors=4871,random=861598,algorithm=211807),smoke_seed=20270901,smoke_authors=300,
             cut_range='auto',cut='spline',n_splits=20,cluster='creator',tests=rows)
    save(O/'results.json',obj)
