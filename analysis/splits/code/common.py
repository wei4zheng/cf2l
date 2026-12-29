import sys
if __name__ == '__main__':
    print('Usage: python analysis/splits/code/common.py Library module. Use prep.py and test.py in this directory.')
    sys.exit(0)
import os,sys,time,json,ctypes,subprocess
from pathlib import Path
sys.dont_write_bytecode=True
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS OMP_THREAD_LIMIT LOKY_MAX_CPU_COUNT NUMBA_NUM_THREADS VECLIB_MAXIMUM_THREADS POLARS_MAX_THREADS RAYON_NUM_THREADS ARROW_NUM_THREADS'.split():os.environ[key]='1'
import psutil
W=Path(__file__).resolve().parents[1]; S=W.parent; O=W/'results'; C=W/'cache'
K=S/'kuai'
def read(f):return json.loads(f.read_text('utf-8-sig'))
def write(f,v):
    t=f.with_suffix(f'.{os.getpid()}.tmp')
    t.write_text(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.tolist()),'utf8')
    t.replace(f)
def load(d):
    import numpy as np
    with np.load(C/(d+'.npz')) as a:return tuple(a[k] for k in ('y','x','Z','cluster'))

O.mkdir(exist_ok=True)
C.mkdir(exist_ok=True)
