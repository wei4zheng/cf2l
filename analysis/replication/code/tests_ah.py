import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/replication/code/tests_ah.py viewer|author    Run the two learners for one clustering unit.')
    sys.exit(0)
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from encoding import *
from statistics import median
def merge(rows):
    n=len(rows)
    e=sum(all(r[s]['flag']!='insufficient' for s in ('left','right')) for r in rows)
    r2=median(r['r2_x'] for r in rows)
    p=None if 3*e<2*n or r2>.8 else min(1.,2*median(r['p'] for r in rows))
    return dict(p=p,decision='undetermined' if p is None else 'inverted_u' if p<.05 else 'not_shown',eligible=e,r2_x=r2)
def test(unit,learner):
    from cf2l import core
    import fast
    a=make_test()
    args=[a[t].astype(float) for t in ['y','x','z',unit]]
    seed=20270703+int(unit=='author')
    name='test_'+unit+'_'+learner
    rows=[]
    for j,rng in enumerate(np.random.SeedSequence(seed).spawn(20)):
        p=O/f'{name}_{j:02}.json'
        if not p.exists():
            t=time.perf_counter()
            v=core.inverted_u_test(*args,learner=learner,n_splits=1,rngs=[rng],cut_range='auto')
            row=dict(v['splits'][0],r2_x=v['r2_x_splits'][0],seed=seed,split=j,seconds=time.perf_counter()-t)
            k.save(p,row)
            print(name,j,row['seconds'],flush=True)
        rows.append(read(p))
    cuts=[r['cut'] for r in rows if r.get('cut') is not None]
    save(name,dict(seed=seed,strata_seed=20270711,n=len(args[0]),cut_range='auto',cuts=[min(cuts),median(cuts),max(cuts)] if cuts else None,rows=rows,**merge(rows)))
if __name__=='__main__':
    for method in ['cv','linear']:test(sys.argv[1],method)
