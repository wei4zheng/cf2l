import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python peak.py    Simulate the gain peak.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import *
a=read(cache/'base.json')
F=dict(N=a['N'],seed=20271228,draws=100000)
for mode in ['one','two']:
    m=a[mode]
    b,V=np.array(m['beta']),np.array(m['cov'])
    rng=np.random.default_rng(F['seed'])
    sims=rng.multivariate_normal(b[1:],V[1:,1:],size=F['draws'],check_valid='raise')
    counts=np.bincount(np.column_stack([np.zeros(len(sims)),sims]).argmax(axis=1),minlength=10)
    tests=[contrast(b,V,m['df']+1,w) for w in [E[5]-E[4],E[5]-E[6],*tasteW]]
    F[mode]=dict(counts=counts,shares=counts/len(sims),middle=counts[4:7].sum()/len(sims),tests=tests)
    print(mode,counts,[(t['diff'],t['p2']) for t in tests])
save(cache/'F.json',F)