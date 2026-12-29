"""Load complete-log fit and exposure arrays."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'data.py':
    print('Load complete-log fit and exposure arrays.\nHelper module. See the analysis commands for the entry point.')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
import os,sys,ctypes,json,time,pickle
from pathlib import Path
W=Path(__file__).resolve().parents[1]
smoke=sys.argv[1]=='smoke'
assert sys.argv[1] in ['full','smoke']
O=W/('results_g_smoke' if smoke else 'results_g')
C=W/'cache'
os.environ['TMP']=os.environ['TEMP']=str(C)
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='2'
from ctypes import wintypes as t
kernel=ctypes.WinDLL('kernel32',use_last_error=True)
kernel.CreateJobObjectW.restype=t.HANDLE
job=t.HANDLE(kernel.CreateJobObjectW(None,None))
buf=ctypes.create_string_buffer(144)
ctypes.c_uint32.from_buffer(buf,16).value=256
ctypes.c_size_t.from_buffer(buf,112).value=3000000000
if not kernel.SetInformationJobObject(job,9,buf,144) or not kernel.AssignProcessToJobObject(job,t.HANDLE(-1)):raise ctypes.WinError(ctypes.get_last_error())
import numpy as np,pandas as pd
from scipy import sparse
from scipy.special import stdtr
from threadpoolctl import threadpool_limits
limits=threadpool_limits(2)
class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)
def read(p):return json.loads(p.read_text('utf-8-sig'))
def load(s):return np.load(C/(s+'.npy'))
if smoke:C=C/'smoke'
ay=read(W/('results_smoke' if smoke else 'results')/'results.json')
with (W.parent/'fixed_effects/cache'/('results_smokePall.pkl' if smoke else 'resultsPall.pkl')).open('rb') as f:D,u,v,y,n,_,_=Loader(f).load()
inputs,info=pd.read_pickle(W.parent/'gain/cache'/f'inputs{smoke}.pkl')
Y,old=inputs['all']
assert np.array_equal(Y[:,0],y[:,0])
click=Y[:,0].astype(float)
del inputs,Y,y
B,au=np.unique(D.auth,return_inverse=True)
au=au.ravel().astype('i')
B=len(B)
k=D.bin.astype('i')
s0=n+info['all']['base_overlap_S']
R=np.arange(n,dtype='i')
S=np.arange(s0,len(u),dtype='i')
both=np.intersect1d(v[R],v[S])
r=R[np.isin(v[R],both)]
i0=np.r_[r,S[np.isin(v[S],both)]]
m=load('M2')
e=load('E2')
assert np.array_equal(np.isfinite(m),np.isfinite(e))
ii=i0[np.isfinite(m[i0])]
rr=ii[ii<n]
