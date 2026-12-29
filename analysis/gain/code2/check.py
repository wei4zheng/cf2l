"""Build the fixed-effect reference fit required by models and boot."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'check.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Build the fixed-effect reference fit required by models and boot.\nUsage: python check.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache2', 'results2']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from base import *
def pdesign(i,cols):
    ti,parts=D.parts[-1]
    assert D.meta['columns'][-3:]==['sin','cos','weekend']
    s=i>=n
    z=np.empty((len(i),13+len(cols)))
    for k in range(1,10):z[:,k-1]=s&(binid[i]==k)
    z[:,9]=s
    for j,p in enumerate(parts):z[:,10+j]=p[ti[i]]
    for j,c in enumerate(cols):z[:,13+j]=Y[i,c]
    return z
def verify():
    out={}
    for mode in ['P2','L1']:
        i,a,b=prune(np.arange(len(u)) if mode=='P2' else R[np.isfinite(M[R])])
        z=pdesign(i,[0,3]) if mode=='P2' else taste(i)
        step,err,_=project(z,a,b)
        k=13 if mode=='P2' else 10
        x=z[:,:k]
        beta=np.linalg.solve(x.T@x,x.T@z[:,k:])*100
        def compare(key,obs,ref):
            delta=np.array(obs)-ref
            out[key]=dict(value=obs,reference=ref,difference=delta,ok=np.all(abs(delta)<.001),N=len(i),steps=step,error=err)
        if mode=='P2':
            ref=ap['all']['results']
            compare('O1',beta[4,0],ref['O1']['beta'][5])
            compare('G3',beta[[4,8],1],np.array(ref['G3']['beta'])[[5,9]])
            if not smoke:
                assert abs(beta[4,0]-10.58)<.01
                out['O1']['difference_10_584']=beta[4,0]-10.584
                out['O1']['ok'] &= abs(beta[4,0]-10.584)<.001
        else:
            def select(t):return np.array([t[0],np.mean(t[4:7]),t[9]])
            compare('L1',select(beta[:,0]),select(ap['L1']['beta']))
        del x,z
    print(out,flush=True)
    save(C/(tag+'check.json'),out)
if __name__=='__main__':verify()
