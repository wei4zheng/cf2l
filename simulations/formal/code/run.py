import sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parents[3]))
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.modules['rich'] = None
import cf2l
assert Path(cf2l.__file__).resolve().parent == CODE.parents[2]/'cf2l'
from cf2l.ablation import ablation, iter_ablation
from cf2l.strict import strict_practice
from cases import GROUPS, TRUTH, make
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np


PROBE = {'R': ('R60','R75','R80','Q75','N75'), 'C': ('O1','O2'),
         'A': ('G4','K1','U1','G2'), 'D': ('C3',), 'B': ('K1','G2')}
PROBE_REPS = 96


def seed_for(group,g,i,probe):
    return [779 if probe else 20270107,i,GROUPS[group][2][g][0]]


def trial(group,g,i,probe=False):
    start = time.perf_counter()
    n,G,table = GROUPS[group]
    seed = seed_for(group,g,i,probe)
    args = make(g,n,G,np.random.default_rng(seed))
    cells = iter_ablation(*args,seed=seed+[2])
    methods = dict([next(cells)])
    main_seconds = time.perf_counter()-start
    complete = n!=5000 or i<500
    if complete and not probe:
        methods.update(cells)
    extra_seconds = time.perf_counter()-start-main_seconds
    if n==5000 and not probe:
        methods['auto'] = cf2l.inverted_u_test(*args,seed=seed+[2],cut_range='auto')
    for result in methods.values():
        for s,score in zip(result['splits'],result['r2_x_splits']):
            s['r2_x'] = score
            s.setdefault('test_cut',s['cut'])
    row = dict(group=group,g=g,n=n,G=G,i=i,seed=seed,methods=methods,main_seconds=main_seconds)
    if probe:
        return dict(row,seconds=time.perf_counter()-start)
    for fun in (cf2l.quadratic,cf2l.lind_mehlum,cf2l.two_lines):
        r = methods[fun.__name__] = fun(*args)
        r.update(verdict='inverted_u' if r['hit'] else 'not_shown',
                 reason=None if r['hit'] else 'criteria_not_met')
    strict = strict_practice(*args)
    for k,checks in zip(('S1','S2','S3','S4'),('a','a b1','a b2 c','a b2 c d')):
        failed = [v for v in checks.split() if not strict[v]]
        methods[k] = dict(hit=bool(strict[k]),reason=','.join(failed) or None,
                          verdict='not_shown' if failed else 'inverted_u')
    peaks = {}
    peak_start = time.perf_counter()
    if complete and g in TRUTH:
        for knots in (3,'cv'):
            p = peaks[str(knots)] = cf2l.peak_set(*args,knots=knots,seed=seed+[3])
            truth = TRUTH[g]
            target = p['grid'][-1] if truth is None else min(p['grid'],key=lambda t:abs(t-truth))
            p.update(truth=truth,nearest=target,cover=target in p['points'])
    extra_seconds += time.perf_counter()-peak_start
    return dict(row,peaks=peaks,extra_seconds=extra_seconds,
                strict=strict,seconds=time.perf_counter()-start)


def native(x):
    if isinstance(x,dict):
        return {k:native(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,np.ndarray)):
        return [native(v) for v in x]
    if isinstance(x,np.generic):
        x = x.item()
    if isinstance(x,float) and not np.isfinite(x):
        return str(x)
    return x


def atomic(path,data):
    temp = path.with_suffix('.tmp')
    temp.write_text(data,encoding='utf8',newline='')
    temp.replace(path)


def path_for(out,group,g,i):
    return out/'rows'/f'{group}_{g}_{i:04d}.json'


def read_row(path,group,g,i,probe=False):
    r = json.loads(path.read_text(encoding='utf8'))
    n,G,cases = GROUPS[group]
    assert (r['group'],r['g'],r['n'],r['G'],r['i'],r['seed']) == (
        group,g,n,G,i,seed_for(group,g,i,probe))
    return r


def simulate(out,smoke,probe=False):
    (out/'rows').mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    added = existing = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for group,(_,_,table) in GROUPS.items():
            if probe:
                table = {g:(table[g][0],PROBE_REPS) for g in PROBE.get(group,())}
                if not table:
                    continue
            begin = time.perf_counter()
            jobs = set()
            for i in range(2 if smoke else max(v[1] for v in table.values())):
                for g,(_,count) in table.items():
                    if i>=count:
                        continue
                    path = path_for(out,group,g,i)
                    if args.only and path.stem not in args.only: continue
                    if path.exists():
                        read_row(path,group,g,i,probe)
                        existing += 1
                    else:
                        jobs.add(pool.submit(trial,group,g,i,probe))
            submitted = len(jobs)
            for job in as_completed(jobs):
                jobs.remove(job)
                r = job.result()
                path = path_for(out,group,r['g'],r['i'])
                atomic(path,json.dumps(native(r),allow_nan=False,separators=(',',':')))
                added += 1
                print(path.name,round(r['seconds'],3),flush=True)
            print(group,submitted,'elapsed',time.perf_counter()-begin,flush=True)
    print('existing',existing,'added',added,'elapsed',time.perf_counter()-start)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true')
    mode.add_argument('--full',action='store_true')
    mode.add_argument('--probe',action='store_true')
    parser.add_argument('--only',nargs='+',help='checkpoint stems, e.g. '+'A_G2_0000')
    parser.add_argument('--jobs',type=int,default=1)
    args = parser.parse_args()
    out = CODE.parent/('results_smoke2' if args.smoke else 'results_probe' if args.probe else 'results')
    simulate(out,args.smoke,args.probe)
