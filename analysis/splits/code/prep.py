import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/splits/code/prep.py A|B    Build cached split inputs for Pure (A) or 1K (B).')
    sys.exit(0)
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIEWER_KEY = 'user_id'

from common import *
import numpy as np,importlib.util
def module(path):
    spec=importlib.util.spec_from_file_location('reader',path/'code/run.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.smoke=False;m.out=O
    return m
def save(d,y,x,z,c,**kw):
    f=C/(d+'.npz')
    if f.exists():return
    assert np.array_equal(c,np.asarray(c,float))
    with f.with_suffix('.tmp').open('wb') as h:
        np.savez(h,**{k:np.asarray(v,float) for k,v in dict(y=y,x=x,Z=z,cluster=c,**kw).items()})
    f.with_suffix('.tmp').replace(f)
    print(d,z.shape,flush=True)
d=sys.argv[1]
if d not in ('A','B'):raise SystemExit('Expected A or B')
k=module(K)
if d=='A':
    a,z,*_=k.dataset('A','X1','is_click','base')
    for name in ('S','R'):
        h=a.S.eq(int(name=='S'));v=a[h]
        save(name,v.is_click,v.X1,z[h].values,v[CREATOR_KEY],user=v[VIEWER_KEY])
else:
    # reuse the same frozen input in all B designs
    p=k.cache/'s2_2000.pkl'; raw=k.pd.read_pickle(p)
    def cached(path):
        assert path==p
        return raw
    k.pd.read_pickle=cached
    for name,x,y,v in [('video','X1','Ya','base'),('show','X1','Ya','show'),('caption','X2','Ya','base'),('valid','X1','Yb','base')]:
        a,z,*_=k.dataset('B',x,y,v)
        save(name,a[y],a[x],z.values,a[CREATOR_KEY])
        if name=='video':save('log_rate',a.Ya-a.exposure,a.X1,z.values,a[CREATOR_KEY])
