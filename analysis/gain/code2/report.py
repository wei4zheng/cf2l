"""Combine the bootstrap draws and estimate shares of the gain."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'report.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Combine the bootstrap draws and estimate shares of the gain.\nUsage: python report.py [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache2', 'results2']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from base import *
r=read(C/(tag+'models.json'))
boot=read(C/(tag+'boot.json'))
assert len(boot)==300
beta=np.array([q['beta'] for q in boot])
delta=np.array([q['delta'] for q in boot])
draw=beta*delta
l=r['L2']
b=np.array(r['L1']['beta'])*l['beta']
def gaps(x):return x[...,5,None]-x[...,[0,9]]
def ci(x):return np.percentile(x,[2.5,97.5],axis=0).T
z=r['L3']=dict(beta=b,ci=ci(draw),diff=gaps(b),draws=len(draw))
for key,obj in [('common_period',r),('original_specification',ap)]:
    den=gaps(np.array(obj['all']['results']['O1']['beta']))
    z[key]=dict(actual=den,pct=100*gaps(b)/den,interval=ci(100*gaps(draw)/den),N=obj['all']['meta']['n' if obj is ap else 'N'])
g=z['common_period']
lo,hi=g['interval'][0]
passed=r['L1']['t']>5
rules=r['rules']={}
rules['fit_accuracy']='accuracy_'+['no_duration_pattern','rise_only','fall_only','rise_then_fall'][l['pair'][0]['passed']+2*l['pair'][1]['passed']] if passed else 'undetermined'
rules['explained_share']=('partial_taste_explanation(met)' if g['pct'][0]>=30 and (lo>0 or hi<0) else 'not_met') if passed else 'undetermined'
rules['G']={m:{k:q['rule'] for k,q in r[m]['results'].items()} for m in ['all','cap']}
rules['period_comparison']='common_period_result_'+('unchanged' if rules['G']['all']['O1']=='rise_then_fall' else 'changed')
r['unfinished']=[]
print(rules,l['pair'],z['common_period'],flush=True)
folder=C if smoke else O
save(folder/'results.json',r)
