"""Estimate the additional calendar and session-position specifications."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'ba2.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate the additional calendar and session-position specifications.\nUsage: python ba2.py smoke | full')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import os,sys,json,pickle,ctypes,traceback,time
from pathlib import Path
W=Path(__file__).resolve().parents[1]
C=W/'cache'
smoke=sys.argv[1]=='smoke'
assert sys.argv[1] in ['smoke','full']
O=W/('results_smoke' if smoke else 'results')
if smoke:C=C/'smoke'
sys.dont_write_bytecode=True
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='2'
os.environ['TMP']=os.environ['TEMP']=str(C)
def limit():
    from ctypes import wintypes as t
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.restype=t.HANDLE
    job=t.HANDLE(k.CreateJobObjectW(None,None))
    buf=ctypes.create_string_buffer(144)
    ctypes.c_uint32.from_buffer(buf,16).value=256
    ctypes.c_size_t.from_buffer(buf,112).value=3900000000
    if not k.SetInformationJobObject(job,9,buf,144) or not k.AssignProcessToJobObject(job,t.HANDLE(-1)):raise ctypes.WinError(ctypes.get_last_error())
limit()
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from scipy import sparse
from scipy.special import stdtr,expit,logit
from threadpoolctl import threadpool_limits
limits=threadpool_limits(2)
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
P=W.parents[1]/'data/KuaiRand'
T=P/'27K/extracted/KuaiRand-27K/data'
Q=P/'Pure/KuaiRand-Pure/data'
AP=W.parent/"gain"
def save(path,r):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False,indent=2),'utf8')
    tmp.replace(path)
class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)
with (W.parent/'fixed_effects/cache'/('results_smokePall.pkl' if smoke else 'resultsPall.pkl')).open('rb') as stream:
    D,u,v,y,n,_,_=Loader(stream).load()
inputs,info=pd.read_pickle(AP/'cache'/f'inputs{smoke}.pkl')
Y,M=inputs['all']
assert np.array_equal(Y[:,0],y[:,0])
del y
A,author=np.unique(D.auth,return_inverse=True)
author=author.ravel()
B=len(A)
binid=D.bin
R=np.arange(n)
S=np.arange(n+info['all']['base_overlap_S'],len(u))
def prune(i):
    a,b=D.parts[1][0],D.parts[0][0]
    while True:
        count=len(i)
        for ids in (a,b):
            j=ids[i]
            i=i[np.bincount(j)[j]>1]
        if count==len(i):break
    return i,*(pd.factorize(ids[i])[0].astype('int32') for ids in (a,b))
def incidence(a):
    return sparse.csr_matrix((np.ones(len(a)),(a,np.arange(len(a),dtype='int32'))))
def project(z,a,b):

    U,V=incidence(a),incidence(b)
    cross=U@V.T
    back=cross.T.tocsr()
    nu,nv=np.diff(U.indptr)[:,None],np.diff(V.indptr)[:,None]
    us,vs=U@z,V@z
    x=us/nu
    for step in range(1,501):
        y=(vs-back@x)/nv
        change=(us-cross@y)/nu-x
        err=np.abs(change).max()
        if err<1e-8:break
        x+=change
    else:raise ArithmeticError(err)
    for l in range(0,len(a),50000):
        j=slice(l,l+50000)
        z[j]-=x[a[j]]+y[b[j]]
    return cross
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
from scipy.sparse.csgraph import connected_components
import gc,psutil
del inputs,M,_
out={'mode':sys.argv[1]}
keys='user_id video_id time_ms is_rand'.split()
types=dict(user_id='uint16',video_id='int32',time_ms='int64',is_rand='uint8',tab='uint8',play_time_ms='int32',date='int32',hourmin='uint16',is_click='uint8',long_view='uint8')
def chunks(path,cols):
    return pd.read_csv(path,usecols=cols,dtype={k:types[k] for k in cols},chunksize=300000,nrows=5000000 if smoke else None)
def pure():
    start=0
    times=[];hist=[]
    for src in ['random','standard']:
        for path in sorted(Q.glob('log_'+src+'*csv')):
            for d in chunks(path,keys+['date','hourmin','tab','is_click','long_view']):
                d=d[d.tab==1]

                q=d[d.video_id.isin(vids)]
                end=start+len(q)
                t=slice(start,end)
                assert np.array_equal(u[t],q.user_id) and np.array_equal(v[t],q.video_id)
                assert np.array_equal(Y[t,:2],q[['is_click','long_view']].values)
                assert np.array_equal(q.date.between(20220422,20220508),(np.arange(start,end)<n)|(np.arange(start,end)>=S[0]))
                times.append(q[keys+['date','hourmin']])
                start=end
        assert start==(n if src=='random' else len(u))
    f=pd.concat(times,ignore_index=True).iloc[I].copy()
    f['row']=I
    assert np.array_equal(f.is_rand,I<n)
    return f
vids=pd.unique(v)
both=np.intersect1d(v[R],v[S])
I=np.r_[R[np.isin(v[R],both)],S]
assert np.isin(v[S],both).all()
def rankfe(graph):
    return sum(graph.shape)-connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
def batches(N):
    for j in range(0,N,12000):yield slice(j,j+12000)
intro='Post hoc sensitivity models. The primary specification remains T2.'
old=json.loads((O/'results.json').read_text('utf-8-sig'))
out['design']=intro
models2=['T2b','T2c','T2d']
ys=['O1','long_view']
labels=['0','1–4','5–9','10–19','20–39','40–79','80–159','160–319','≥320']
def sample():
    f=pure()
    p=pd.read_parquet(C/'pool.parquet',columns=keys+['pos','age','slot','day'])
    if smoke:
        last=max(m['last_row'][0] for m in old['order'][:2])
        f=f[f.user_id<=last]
        assert len(f)==old['reconciliation2']['N'],len(f)
    g=f.merge(p.drop_duplicates(),on=keys,validate='m:1')
    assert len(g)==old['description']['N']==(2982 if smoke else 1073405)
    g['group']=binid[g.row]+1
    g['click']=Y[g.row,0];g['lv']=Y[g.row,1]
    assert np.array_equal(np.bincount(g['group']-1+10*(1-g.is_rand)),old['description']['counts'])
    return g
def bins(g):
    m={}
    for k,edges in [('pos',[1,5,10,20,40]),('fine',[1,5,10,20,40,80,160,320]),('age',[2,4,8,15,31]),('slot',12),('day',17)]:
        if isinstance(edges,list):
            x=np.searchsorted(edges,g['pos' if k=='fine' else k],'right')
            num=len(edges)+1
        else:x=g[k].to_numpy();num=edges
        parts=[[i] for i in range(num)]
        totals=list(np.bincount(x,minlength=num))
        while len(parts)>1 and min(totals)<len(g)*.01:
            j=next(i for i,t in enumerate(totals) if t<len(g)*.01)
            if j==len(parts)-1 or (k=='slot' and parts[j][-1]==5 and j):j-=1
            parts[j]+=parts.pop(j+1);totals[j]+=totals.pop(j+1)
        m[k]=parts
        g[k+'_m']=np.repeat(np.arange(len(parts),dtype='i1'),list(map(len,parts)))[x]
    assert len(m['day'])==17
    out['binned']=m
    return m
def describe(g):
    pct=[10,25,50,75,90,95,99]
    rows2=[]
    for h in [0,1,6,10]:
        for r in [1,0]:
            x=g.loc[((g['group']==h)|(h==0))&(g.is_rand==r),'pos']
            rows2.append([h or 'pooled','random' if r else 'algorithm',len(x),*np.percentile(x,pct)])
    b=np.searchsorted([1,5,10,20,40,80,160,320],g.pos,'right')
    ct=np.bincount((g['group'].astype(int)-1+10*(1-g.is_rand))*9+b,minlength=180).reshape(20,9)
    sh=ct/ct.sum(1)[:,None]
    flag=(ct[:10]<30)&(ct[10:]>0)
    bad=ct[10:][flag].sum();total=ct[10:].sum()
    out['pos']=dict(percentiles=pct,quantiles=rows2,original_bins=labels,repetitions=ct,fraction=sh,insufficient=flag,sparse_cells=flag.sum(),sparse_exposures=bad,algorithm_exposures=total,proportion=bad/total)
def checkrank(gram,names,model):
    keep=list(range(len(names)));trace=[]
    out['rank'][model]=trace
    while True:
        H=gram[np.ix_(keep,keep)]
        norm=np.sqrt(H.diagonal());norm[norm==0]=1
        ev,V=np.linalg.eigh(H/norm[:,None]/norm)
        zero=ev<1e-10
        assert ev.min()>-1e-10
        r=int((~zero).sum())
        involved=[names[j] for j,vv in zip(keep,np.linalg.norm(V[:,zero],axis=1)) if vv>1e-7]
        rec=dict(columns=len(keep),rank=r,largest_zero=ev[zero].max() if zero.any() else None,smallest_nonzero=ev[~zero].min(),collinear_columns=involved)
        trace.append(rec)
        if r==len(keep):return keep
        if set(involved)&set(names[:10]):raise ValueError('algorithm_collinear '+str(involved))
        if ev[~zero].min()<1000*max(abs(ev[zero])):raise ArithmeticError('eigenvalues_not_separated')
        age=[s for s in involved if s.startswith('age') and model=='T2d']
        dates=[s for s in involved if s.startswith('day') and int(s[3:].split('×')[0]) in [1,2,8,9,15,16]]
        dates.sort(key=lambda x:-int(x[3:].split('×')[0]))
        choices=age+dates+(involved if smoke else [])
        if not choices:raise ValueError(involved)
        rec['removed']=choices[0]
        keep.remove(names.index(choices[0]))
def fitmodel(X,names,c,fe,model):
    target=names[:9]
    N=len(c);G=c.max()+1
    K=len(names)
    gram=np.zeros((X.shape[1],)*2)
    for sl in batches(N):
        w=np.asarray(X[sl],float)
        gram+=w.T@w
    keep=checkrank(gram,names,model)
    r=len(keep)
    drop=[s for j,s in enumerate(names) if j not in keep]
    inv=np.linalg.inv(gram[np.ix_(keep,keep)])
    coef=inv@gram[keep,K:]
    L=np.eye(K)[:len(target),keep]
    scale=np.sqrt(G/(G-1)*(N-1)/(N-fe-len(keep)))
    result=dict(N=N,G=G,fixed_effect_rank=fe,original_columns=K,original_rank=r,retained=len(keep),removed=drop)
    scores={}
    for ell,key in enumerate(['O1','long_view'][:X.shape[1]-K]):
        weights=np.zeros((K,len(L)))
        weights[keep]=inv@L.T
        bb=np.zeros(K);bb[keep]=coef[:,ell]
        score=np.zeros((G,len(L)))
        for sl in batches(N):
            w=np.asarray(X[sl],float)
            res=w[:,K+ell]-w[:,:K]@bb
            score+=sparse.csr_matrix((res,(c[sl],np.arange(len(w)))),shape=(G,len(w)))@(w[:,:K]@weights)
        score*=100*scale
        beta=bb[:len(L)]*100
        q=dict(beta=beta,se=np.linalg.norm(score,axis=0))
        contrast=np.eye(9)[[4,4]].copy();contrast[1,8]-=1
        d=contrast@beta
        sc=score@contrast.T
        se=np.linalg.norm(sc,axis=0)
        t=np.divide(d,se,out=np.zeros(2),where=se>0)
        q.update(diff=d,contrastSE=se,t=t,p=stdtr(G-1,-t),peak=1+np.r_[0,beta].argmax())
        scores[key]=sc
        result[key]=q
    return result,scores
def compare(model,ans):
    assert all(ans[k]==old[model][k] for k in ['N','G','fixed_effect_rank','retained'])
    err={y:{k:abs(ans[y][k]-old[model][y][k]) for k in ['diff','contrastSE']} for y in ys}
    out['reconciliation'][model]=err
    assert max(max(e) for d in err.values() for e in d.values())<1e-5,err
def ratio2(ans,ss,s0):
    for y in ys:
        d0=out['T0'][y]['diff'];d=ans[y]['diff']
        q=1-d/d0
        se=np.linalg.norm(s0[y]*d/d0**2-ss[y]/d0,axis=0)
        ans[y].update(difference_in_differences=d0-d,difference_in_differencesSE=np.linalg.norm(s0[y]-ss[y],axis=0),share=q,shareSE=se,interval=np.c_[q-1.95996398454*se,q+1.95996398454*se])
    if not smoke:
        x=ans['O1']
        up,down=(x['diff']>0)&(x['p']<.025)
        ans.update(timing_shape=['undetermined','rise, no_fall','fall, no_rise','controlling_for_timing, gain_still_rises_then_falls'][int(up)+2*int(down)],timing_contribution=['negligible_timing_share','partial_timing_explanation','majority_timing_explanation'][np.searchsorted([.25,.5],x['share'][0],'right')])
def estimate(g):
    levels=bins(g)
    idx,a,b=prune(g.row.to_numpy())
    c=pd.factorize(author[idx])[0]
    N=len(idx)
    z=pdesign(idx,[0,1])
    fe=rankfe(project(z,a,b))
    names=['S×'+str(j) for j in range(2,11)]+['S','sin','cos','weekend']
    t0,s0=fitmodel(z,names,c,fe,'T0')
    out['T0']=t0
    compare('T0',t0)
    write2('T0')
    f=g.set_index('row').loc[idx]
    group=binid[idx]
    def defs(keys0,inter=True):
        return [(k,h,l) for k in keys0 for h in range(1,len(levels[k])) for l in range(10 if inter else 1)]
    base=defs(['age','slot'])
    small=defs(['pos'])
    big=defs(['fine'])
    day=defs(['day'],False)
    extra=[e for e in defs(['day']) if e[-1]]
    X=np.empty((N,14+len(base)+max(len(small),len(big))+len(day)+len(extra)),dtype='f4')
    X[:,:12]=z[:,:12]
    names=names[:12]
    for model,cut,cols in [('T2',0,base+small),('T2b',len(base+small),day),('T2c',len(base),big+day),('T2d',len(base+big+day),extra)]:
        names=names[:12+cut]
        for lo in range(0,len(cols),12):
            sub=cols[lo:lo+12]
            w=np.empty((N,len(sub)))
            for j,(k,h,l) in enumerate(sub):
                x=f[k+'_m'].to_numpy()==h
                w[:,j]=x if not l else x&(group==l)
                names.append(k+str(h)+('×G'+str(l+1) if l else ''))
            project(w,a,b)
            X[:,12+cut+lo:12+cut+lo+len(sub)]=w
            del w
        K=len(names)
        X[:,K:K+2]=z[:,-2:]
        ans,ss=fitmodel(X[:,:K+2],names,c,fe,model)
        ans['removed']=['weekend']+ans['removed']
        out[model]=ans
        if model=='T2':
            compare(model,ans)
            describe(g)
        else:ratio2(ans,ss,s0)
        write2(model)
def execute():
    out.update(rank={},reconciliation={})
    g=sample()
    out['N']=len(g)
    estimate(g)
    gc.collect()
    out['complete']=True
    write2('complete')
def write2(stage):
    out['peak_private_bytes']=psutil.Process().memory_info().peak_pagefile
    save(O/'supplement.json',out)
    print(stage,out['peak_private_bytes'],flush=True)
try:execute()
except Exception:
    out['stopped']=traceback.format_exc()
    write2('stopped')
    raise
