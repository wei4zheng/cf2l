import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/splits/code/test.py S|R wide cv|linear [COUNT]    Resume up to COUNT splits (default 20).')
    sys.exit(0)
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from plans import *
import numpy as np,hashlib
sys.path[:0]=[str(S.parent),str(K/'code')]
from cf2l import core
import fast
from threadpoolctl import threadpool_limits,threadpool_info
limits=threadpool_limits(1)
assert all(v['num_threads']==1 for v in threadpool_info())
d,g,l=sys.argv[1:4]
s=seed(d,g); args=load(d)
orig=core.choose_models
def choose(data,f,rng,learner):
    if learner!='cv':return orig(data,f,rng,learner)
    key=hashlib.sha256(data[-1].tobytes()+f.tobytes()).hexdigest()
    p=C/f'{d}_{s}_{key}.json'
    if p.exists():
        a,b=read(p)
        return tuple(a),tuple(b)
    val=orig(data,f,rng,learner)
    write(p,val)
    return val
core.choose_models=choose
def run(i,n):
    q=core.inverted_u_test(*args,learner=l,n_splits=n,rngs=np.random.SeedSequence(s).spawn(20)[i:i+n],cut_range='auto' if g=='wide' else (.2,.8))
    return unpack(q)

rows=[]
for i in range(int(sys.argv[4]) if len(sys.argv)>4 else 20):
    checkpoint=C/f'{d}_{g}_{l}_{i}.json'
    if not checkpoint.exists():write(checkpoint,run(i,1)[0])
    rows.append(read(checkpoint))
q=merge(rows)
five=merge(rows[:5])

for a in rows:
    cut=a.get('test_cut',a['cut'])
    a.update(proposed_cut=a['cut'],cut=cut,percentile=100*np.mean(args[1]<=cut) if cut is not None else None)
write(path(d,g,l),dict(seed=s,**q,first5=five,rows=rows))
print(tag(d,g,l),five,q,flush=True)
