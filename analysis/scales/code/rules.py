"""Decision rules and creator resampling intervals."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'rules.py':
    print('Decision rules and creator resampling intervals.\nHelper module. See the analysis commands for the entry point.')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
import numpy as np
from scipy.special import stdtr
ORIG=[6786,5846,1062742,976978,765171,5465,4871,861598,211807,7965,15233,25233,41240,62666,80840,99520,128759,168866,231866]
REF=np.array([7.56,8.33,9.25,10.50,8.61,9.21,9.26,8.09,7.69,6.02])
def gate(beta):
    return bool(np.all(abs(beta-REF)<.02))
def s0(values):
    return 'sample_reconstructed' if values==ORIG else 'sample_mismatch'
def verdict(ok):
    return ['undetermined','rise_only','fall_only','rise_then_fall'][int(ok[0])+2*int(ok[1])]
def k2(b,V,G):
    H=np.eye(10)[4:7].mean(0)-np.eye(10)[[0,9]]
    d=H@b
    se=np.sqrt(np.diag(H@V@H.T))
    p=stdtr(G-1,-d/se)
    adj=np.minimum(1,np.maximum(p,2*p.min()))
    return dict(diff=d,se=se,p=p,holm=adj,rule=verdict((d>0)&(adj<.025)))
REPS,SEED=500,20270703
def interval(z):
    return np.quantile(z,[.025,.975],axis=0,method='linear').transpose(1,2,0)
def gs(ci):
    return [verdict(x[:,0]>0) for x in ci]
