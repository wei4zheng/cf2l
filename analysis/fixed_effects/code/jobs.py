import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/jobs.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
from fit import *
import traceback,hashlib
models=['K0','K1','K2','K3','PR','PS','P1','P2']
modes=['cap','all']
def log(msg):
    with (O/'run.log').open('a',encoding='utf8') as f:
        print(time.strftime('%F %T'),msg,file=f)
    print(msg,flush=True)
def file(name):return O/(name+'.json')
def get(name):return read(file(name))
def kzero(data,idx):
    D,u,v,Y,nr,caps,keys=data
    xx,xy=moments(lambda i:D.matrix(idx[i],10),Y[idx],u[idx])
    def run(m):
        X,T=xx[m],xy[m]
        b,inv,H,scale,rank=solve(X,T,10)
        inf=influence(X,T,b,inv,scale)
        n=int(np.trace(X.sum(0)[:10,:10]))
        meta=dict(model='K0',removed=0,n=n,users=len(X),G=len(X),rank=rank,rounds=0,max_mean=None,status='no_fixed_effects')
        if len(X)==len(xx):meta.update(videos=pd.Series(v[idx]).nunique(),authors=pd.Series(D.auth[idx]).nunique())
        return record(meta,keys,b[1:10]-b[:1],inf[:,:,1:10]-inf[:,:,:1],H@b)
    return run

def split_one(data,model,idx,mask,j,zero):
    sides=[]
    for side,m in [('peak_selection',mask),('evaluation',~mask)]:
        r=zero(m) if zero else fit(data,model,idx[m])
        r['meta'].update(split=j,side=side)
        sides.append(r)
    a,b=sides
    tests={}
    if not any('error' in x for x in sides):
        for key,d in a['results'].items():
            peak=d['peak']-1
            t=b['results'][key]
            tests[key]=[difference(t['beta'],t['cov'],peak,end,b['meta']['G']-1) for end in [0,9]]
    return dict(split=j,seed=20270401,sides=sides,tests=tests,smoke=smoke)

def job(data,model,mode):
    name=model+'_'+mode
    D,u,v,Y,nr,caps,keys=data
    if all(file(name+'_'+key).exists() for key in keys):return
    start=time.perf_counter()
    log(name+' start')
    idx=indexes(data,model)
    zero=kzero(data,idx) if model=='K0' else None
    base=name+'_base'
    if not file(base).exists():
        r=zero(slice(None)) if zero else fit(data,model,idx,smoke)
        save(base,dict(r,smoke=smoke,seeds=seeds,q99=caps,encoding=D.meta,bins=bins))
    main=get(base)
    log(name+' '+str(main['meta'].get('check','')))
    issues=[];empty=[];ps={key:[] for key in keys}
    def inspect(r):
        if r['meta'].get('status')=='not_converged':issues.append(r['meta'])
        if 'error' in r:empty.append(dict(groups=r['groups'],**r['meta']))
    inspect(main)
    if model not in ['P1','P2']:
        c=np.unique(u[idx]) if zero else (u if model[0]=='K' else D.auth)[idx]
        for j,m in halves_list(c):
            part=name+f'_split{j:02d}'
            if not file(part).exists():save(part,split_one(data,model,idx,m,j,zero))
            r=get(part)
            for side in r['sides']:inspect(side)
            for key,test in r['tests'].items():ps[key].append([q['p'] for q in test])
            if j%10==0:log(part)
    for key in keys:
        res=dict(model=model,mode=mode,outcome=key,meta=main['meta'],q99=caps,encoding=D.meta,seeds=seeds,smoke=smoke,issues=issues,empty=empty,cluster='viewer' if model[0]=='K' else 'creator')
        if 'results' in main:res.update(main['results'][key])
        if empty:res['shape']='empty_bin_not_estimable'
        elif ps[key]:
            assert len(ps[key])==50
            p=np.minimum(1.,2*np.median(ps[key],axis=0))
            res.update(p=p,shape=['undetermined','rise_only','fall_only','rise_then_fall'][int(p[0]<.05)+2*int(p[1]<.05)])
        save(name+'_'+key,res)
    log(name+f' done {time.perf_counter()-start:.2f}s')

def jobs():
    errors={}
    save('errors',errors)
    for tag in 'KP':
        for mode in modes:
            try:data=dataset(tag,mode)
            except Exception:
                errors[tag+mode]=traceback.format_exc();save('errors',errors);continue
            for model in (['K3','K2','K1','K0'] if tag=='K' else ['P1','P2','PR','PS']):
                try:job(data,model,mode)
                except Halt as e:
                    errors[model+mode]=str(e);save('errors',errors);raise
                except Exception:
                    errors[model+mode]=traceback.format_exc();save('errors',errors);log(errors[model+mode])
            del data
            gc.collect()
    if errors:raise RuntimeError(errors)
