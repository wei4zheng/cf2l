import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[2]))

import os
import sys
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[var] = '1'
import argparse
import importlib.util
import json
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent/'formal'/'code'
sys.path.insert(0, str(FROZEN))
try:
    import cf2l
    import cases
finally:
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != FROZEN]
if (Path(cf2l.__file__).resolve().parent != FROZEN.parents[2]/'cf2l' or
        Path(cases.__file__).resolve() != FROZEN/'cases.py'):
    raise ImportError('wrong snapshot')
import numpy as np
import psutil
import fast
if Path(fast.__file__).resolve() != HERE/'fast.py':
    raise ImportError('wrong fast')
spec = importlib.util.spec_from_file_location('cf2l.corrected', HERE.parents[1]/'cf2l'/'baselines.py')
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)

CELLS = {
    'T': [(g,5000,G) for G in (15,20,30) for g in ('G2','G4','K1')],
    'V': [('V1',5000,100)],
    'S': [(g,*cases.GROUPS[k][:2]) for g,k in zip(('G2','C3','E1','G4'),'ADCA')]
}
REPS = dict(S=200,T=300,V=500)

def design(group, smoke):
    for j,(g,n,G) in enumerate(CELLS[group],1):
        for i in range(2 if smoke else REPS[group]):
            seed = [20270420,'STV'.index(group)+1,j,i]
            yield dict(group=group,g=g,n=n,G=G,i=i,seed=seed)

def methods(d):
    if d['group']=='S':
        for count in (5,20):
            for k in (1,2):
                yield f'cv{count}_{k}', 'cv', count, (.2,.8), k
    else:
        for model in ('cv','linear'):
            yield model, model, 5, (.2,.8), 1
            if model=='cv' or d['group']=='V':
                yield model+'_auto', model, 5, 'auto', 1

def difference(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((difference(a[k],b[k]) for k in a),default=0.)
    if isinstance(a,(list,tuple,np.ndarray)):
        assert len(a)==len(b)
        return max((difference(x,y) for x,y in zip(a,b)),default=0.)
    if isinstance(a,(float,np.floating)):
        return abs(float(a)-float(b))
    assert a==b, (a,b)
    return 0.

def trial(d, smoke):
    fast.cache.clear()
    start = time.perf_counter()
    args = cases.make(d['g'],d['n'],d['G'],np.random.default_rng(d['seed']))
    results, checks = {}, {}
    extra = 0.
    for name,model,count,bounds,k in methods(d):
        seed = d['seed']+[k]
        kw = dict(learner=model,n_splits=count,seed=seed,cut_range=bounds,n_jobs=1)
        r = cf2l.inverted_u_test(*args,**kw)
        results[name] = dict(seed=seed,**{key:r[key] for key in
            ('verdict','p','hit','reason','eligible_splits','valid_splits')})
        if smoke and name=='cv' and d['group']=='T' and d['G']==15 and d['i']==0:
            tick = time.perf_counter()
            cf2l.learners.predict = fast.original
            try:
                ref = cf2l.inverted_u_test(*args,**kw)
            finally:
                cf2l.learners.predict = fast.predict
            checks['fast'] = difference(r,ref)
            extra += time.perf_counter()-tick
    if d['group']!='S':
        v = fixed.two_lines(*args)
        v['verdict'] = ('undetermined' if v.get('reason') else
                        'inverted_u' if v['hit'] else 'not_shown')
        results['two_lines'] = v
    if smoke and d['g']=='G4':
        tick = time.perf_counter()
        checks['G4'] = difference(fixed.two_lines(*args),cf2l.two_lines(*args))
        extra += time.perf_counter()-tick
    if any(not 0<=err<1e-10 for err in checks.values()):
        raise ValueError((d,checks))
    return dict(**d,methods=results,checks=checks,seconds=time.perf_counter()-start-extra,
                peak_bytes=psutil.Process().memory_info().rss,pid=os.getpid())

def atomic(path,text):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)

def path_for(out,d):
    return out/'rows'/'{}_{}_{}_{:04}.json'.format(d['group'],d['g'],d['G'],d['i'])

def read(out,d):
    r = json.loads(path_for(out,d).read_text(encoding='utf8'))
    if any(r[k]!=v for k,v in d.items()):
        raise ValueError(d)
    expected = {name:d['seed']+[k] for name,_,_,_,k in methods(d)}
    if d['group']!='S':
        expected['two_lines'] = None
    if r['methods'].keys()!=expected.keys():
        raise ValueError(d)
    for name,seed in expected.items():
        m = r['methods'][name]
        if m.get('seed')!=seed or m['verdict'] not in ('inverted_u','not_shown','undetermined'):
            raise ValueError(d)
        if m['hit'] != (m['verdict']=='inverted_u'):
            raise ValueError(d)
        if seed:
            p = m['p']
            if (p is None)!=(m['verdict']=='undetermined') or (
                    p is not None and (not 0<=p<=1 or m['hit']!=(p<.05))):
                raise ValueError(d)
    return r

def compute_and_save(out,d,smoke):
    r = trial(d,smoke)
    path = path_for(out,r)
    atomic(path,json.dumps(r,allow_nan=False,ensure_ascii=False))
    print(path.name,round(r['seconds'],2),flush=True)

def worker_setup(smoke):
    if not smoke and os.name=='nt':
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

def simulate(out,smoke):
    (out/'rows').mkdir(parents=True,exist_ok=True)
    added = existing = 0
    # In smoke mode the parent computes one of each pair.
    with ProcessPoolExecutor(max_workers=opts.jobs,
                             initializer=worker_setup, initargs=(smoke,)) as pool:
        for group in 'TVS':
            todo = []
            for d in design(group,smoke):
                if opts.only and path_for(out,d).stem not in opts.only: continue
                try:
                    read(out,d)
                except (FileNotFoundError,ValueError,KeyError,TypeError):
                    todo.append(d)
                else:
                    existing += 1
            jobs = [pool.submit(compute_and_save,out,d,smoke)
                    for d in (todo[::2] if smoke else todo)]
            if smoke:
                for d in todo[1::2]:
                    compute_and_save(out,d,True)
            for f in as_completed(jobs):
                f.result()
            added += len(todo)
    print('existing',existing,'added',added,flush=True)
    return existing,added

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke',action='store_true')
    modes.add_argument('--full',action='store_true')
    parser.add_argument('--only',nargs='+',help='checkpoint stems, e.g. '+'T_G2_15_0000')
    parser.add_argument('--jobs',type=int,default=1)
    opts = parser.parse_args()
    out = HERE/('results_smoke' if opts.smoke else 'results')
    simulate(out,opts.smoke)
