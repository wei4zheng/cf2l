"""Average five draws and resume creator resampling."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'run.py':
    print('Average five draws and resume creator resampling.\nHelper module. See the analysis commands for the entry point.')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
def avg(rows):return {key:np.mean([x[key] for x in rows],axis=0) for key in rows[0]}
def make(mode,m,j,vids,i,p):

    return scores(mode,m,j,vids,i,p)
def points(mode,m,vids,i,p,meta):
    name=mode+str(m)
    part=res.setdefault(name,dict(sample=meta,draws=[]))
    rows=part['draws']
    for j in range(len(rows)+1,6):
        first=mode=='main' and j==1
        s=make(mode,m,j,vids,i,p)
        h=bins(s,r[i])
        x=evaluate(i,s,h,stage=first)
        rows.append(x)
        emit(name+' number%ddecompositions'%j)
        if first:
            saved=(u,v,k,y,t,r,au,B)
            res['simulation']=sim()
            globals().update(zip('u v k y t r au B'.split(),saved))
            res['identity']=dict(N=x['N'],max_error=x['identity_error'],passed=bool(x['identity_error']<1e-8))
            del x['identity_error']
            emit('simulation_and_identity')
            assert res['simulation']['passed'] and res['identity']['passed']
    part['mean']=avg(rows)
    emit(name+' five_draw_average')
    return part['mean']
def bootstrap(name,i,means):
    path=C/(name+'boot.json')
    rows=json.loads(path.read_text('utf8')) if path.exists() else []
    gen=rng(20271229)
    data=[]
    for j in range(1,6):
        with np.load(C/f'{name}_{j}.npz') as f:
            assert np.array_equal(f['i'],i)
            s=f['s']
            data.append((s,bins(s,r[i])))
    for j in range(300):
        freq=np.bincount(gen.integers(B,size=B),minlength=B)
        if j<len(rows):continue
        x=evaluate(i,*data[j%5],freq)
        rows.append(x)
        if j==0 or (j+1)%25==0:
            write(path,dump(rows))
            res[name]['bootstrap_draws']=len(rows)
            emit(name+' bootstrap '+str(len(rows)))
    stats=res[name]['bootstrap']={}
    for key in rows[0]:
        arr=np.array([x[key] for x in rows])
        se=arr.std(0,ddof=1)
        z=stats[key]=dict(SE=se,interval=np.percentile(arr,[2.5,97.5],axis=0))
        if key.endswith('contrast'):
            stat=means[key]/se
            p=ndtr(-stat)
            z.update(t=stat,p=p,Holm=holm(p))
    emit(name+' bootstrap_interval')
    return stats
def rules(mn,st):
    q=res['decision']
    def passed(key):return (mn[key]>0)&(st[key]['Holm']<.025)
    okg=passed('gcontrast').all()
    q['gain_gate']='gain_rise_then_fall' if okg else 'failed'
    ok1=mn['t']>5
    q['score_signal']='informative' if ok1 else 'failed'
    for rule,key,label in [('iv_shape','IVcontrast','leverage'),('accuracy_shape','accuracycontrast','accuracy')]:
        a,b=passed(key)
        q[rule]=(['no_duration_pattern','rise_only','fall_only',label+'rise_then_fall'][int(a)+2*int(b)] if ok1 else 'undetermined')
    for rule,key in [('iv_share','shareIV'),('bin_share','shareB')]:
        ci=st[key]['interval'][:,0]
        q[rule]='no_decision' if not okg else 'undetermined' if not ok1 else 'met' if mn[key][0]>=.30 and ci.prod()>0 else 'not_met'
    emit('primary_decision')
def main():
    load()
    for m in [20,10]:
        vids,i,p,d=sample('main',m)
        res['coverage']=d
        if d['coverage']>=1500 and d['by_group'].min()>=100:break
        res['coverage_failed'+str(m)]=d
    else:
        res['decision']['coverage_gate']='failed';emit('coverage_gate_stopped');return
    res['decision']['coverage_gate']='passed'
    emit('full_coverage')
    mn=points('main',m,vids,i,p,d)
    st=bootstrap('main'+str(m),i,mn)
    rules(mn,st)
try:
    main()
except Exception as ex:
    res['interrupted']=str(ex)
    emit('interrupted '+str(ex))
    raise
