import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python curves.py    Compute the weighted and unweighted intervals for Figure D1.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, pickle
import numpy as np
import pandas as pd
home=Path(__file__).resolve().parents[1]
root=home.parent
archive=home/'cache/D.json'
def read(p):
    return json.loads(p.read_bytes())

class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)

def bootstrap():
    with (root/'fixed_effects/cache/resultsPall.pkl').open('rb') as stream:
        D,u,v,y,n,_,_=Loader(stream).load()
    inputs,info=pd.read_pickle(root/'gain/cache/inputsFalse.pkl')
    Y=inputs['all'][0]
    np.testing.assert_array_equal(Y[:,0],y[:,0])
    R=np.arange(n)
    S=np.arange(n+info['all']['base_overlap_S'],len(u))
    both=np.r_[R[np.isin(v[R],pd.unique(v[S]))],S]
    t=pd.DataFrame(dict(video=v[both],creator=D.auth[both],g=D.bin[both],random=both<n,y=Y[both,0]))
    tab=t.groupby(['video','creator','g','random']).y.agg(['size','sum']).unstack().dropna()
    nr,na,cr,ca=[tab[col][flag].to_numpy(float) for col in ['size','sum'] for flag in [True,False]]
    g=tab.index.get_level_values('g').to_numpy(int)
    ids,j=np.unique(tab.index.get_level_values('creator'),return_inverse=True)
    G=len(ids)
    ref=read(archive)
    assert (len(t),len(tab),G)==(1073405,5465,4871)
    w=nr*na/(nr+na)
    def sums(x):return np.bincount(g,x,minlength=10)
    for key,x in zip(('nv','nr','na'),(None,nr,na)):
        np.testing.assert_array_equal(sums(x),ref[key])
    def rates(freq):
        f=freq[j]
        z=w*f
        return np.array([sums(z*x)/sums(z) for x in (cr/nr,ca/na)]+
                        [sums(f*c)/sums(f*m) for c,m in ((cr,nr),(ca,na))])
    mean=rates(np.ones(G))*100
    rng=np.random.default_rng(20270703)
    d=np.array([rates(np.bincount(rng.integers(G,size=G),minlength=G)) for _ in range(500)])
    lo,hi=np.percentile(d*100,[2.5,97.5],axis=0)
    np.testing.assert_array_equal(mean,[ref[k] for k in ('r','a','plain_r','plain_a')])
    for key,x in [('lo',lo),('hi',hi)]:
        np.testing.assert_array_equal(x[:2],ref[key][:2])
    print('D exact: counts, means, weighted intervals',flush=True)
    return mean,lo,hi

if __name__=='__main__':
    result=dict(zip(('mean','lo','hi'), bootstrap()))
    (home/'results/curves.json').write_text(json.dumps(result,default=lambda a:a.tolist(),indent=2),encoding='utf8')
