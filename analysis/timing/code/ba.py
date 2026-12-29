"""Rebuild sessions and estimate timing models."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'ba.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Rebuild sessions and estimate timing models.\nUsage: python ba.py smoke | full')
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
C.mkdir(exist_ok=True)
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
def emit(name,val):
    out[name]=val
    save(O/'results.json',out)
    print(time.strftime('%H:%M:%S'),name,psutil.Process().memory_info().peak_pagefile//1000000,flush=True)
keys='user_id video_id time_ms is_rand'.split()
types=dict(user_id='uint16',video_id='int32',time_ms='int64',is_rand='uint8',tab='uint8',play_time_ms='int32',date='int32',hourmin='uint16',is_click='uint8',long_view='uint8')
logs=sorted(T.glob('log_standard_4_22*csv'))
rand=next(T.glob('log_random*csv'))
def chunks(path,cols):
    return pd.read_csv(path,usecols=cols,dtype={k:types[k] for k in cols},chunksize=300000,nrows=5000000 if smoke else None)
def pure():
    start=0
    times=[];hist=[]
    for src in ['random','standard']:
        for path in sorted(Q.glob('log_'+src+'*csv')):
            for d in chunks(path,keys+['date','hourmin','tab','is_click','long_view']):
                d=d[d.tab==1]
                if src=='standard':hist.append(d[['video_id','time_ms']])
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
    return f,pd.concat(hist,ignore_index=True)
def order():
    meta=[];users=set();pool=[];last=None;latest=np.full(65536,-1,dtype="i8")
    for path in logs+[rand]:
        if path==rand:last=None
        badu=badt=N=0;overlap=set();reverse=set()
        for d in chunks(path,keys):
            h=d.user_id.to_numpy().astype('i4');t=d.time_ms.to_numpy()
            if not N:
                first=[h[0],t[0]];prev=last
            if last is not None:
                badu+=int(h[0]<last[0]);badt+=int(h[0]==last[0] and t[0]<last[1])
            badu+=np.count_nonzero(h[1:]<h[:-1])
            badt+=np.count_nonzero((h[1:]==h[:-1])&(t[1:]<t[:-1]))
            last=[h[-1],t[-1]]
            if path!=rand:
                users.update(np.unique(h))
                if path==logs[0]:np.maximum.at(latest,h,t)
                else:
                    overlap.update(np.unique(h[latest[h]>=0]))
                    reverse.update(np.unique(h[latest[h]>t]))
            if not smoke:users.update(np.unique(h))
            pool.append(d[d.video_id<7583])
            N+=len(d)
            if N%15000000==0:print(path.name,N,flush=True)
        meta.append(dict(file=path.name,N=N,unsorted_viewers=badu,time_reversal=badt,repeated_viewers=len(overlap),cross_file_reversals=len(reverse),preceding_last_row=prev,first_row=first,last_row=last))
    emit('order',meta)
    return pd.concat(pool,ignore_index=True),sorted(users)
def gate():
    z=pdesign(rows,[0,1])
    project(z,a,b)
    beta=np.linalg.solve(z[:,:13].T@z[:,:13],z[:,:13].T@z[:,13])*100
    diff=np.array([beta[4],beta[4]-beta[8]])
    ok=max(abs(diff-[8.97,5.27]))<.01
    emit('reconciliation1',dict(N=len(rows),cached_creators=B,creator=len(pd.unique(author[rows])),difference=diff,passed=ok))
    assert smoke or ok
def match(f,pool,users):
    if smoke:f=f[f.user_id.isin(users)]
    test=f.merge(pool.drop_duplicates(keys).assign(found=1),on=keys,how='left',validate='m:1')
    found=test.found.count()
    emit('reconciliation2',dict(N=len(test),found=found,share=found/len(test),by_mode=test.groupby('is_rand').found.agg(['count','size']).to_dict('index')))
    assert smoke or found/len(test)>=.995
    return test[test.found==1].drop(columns='found')
vids=pd.unique(v)
both=np.intersect1d(v[R],v[S])
I=np.r_[R[np.isin(v[R],both)],S]
assert np.isin(v[S],both).all()
rows,a,b=prune(I)
def begin():
    gate()
    f,hist=pure()
    pool,users=order()
    f=match(f,pool,users)
    return f,hist,users
if 'pre' in sys.argv:begin();sys.exit()
def stream(path):
    it=iter(chunks(path,keys+['play_time_ms','tab']))
    d=next(it)
    for lo in range(0,65536,128):
        buf=[]
        while d is not None:
            j=d.user_id.to_numpy().searchsorted(lo+128)
            if j:buf.append(d.iloc[:j])
            if j<len(d):
                d=d.iloc[j:]
                break
            d=next(it,None)
        yield buf
def session(f,hist,users):
    def fallback(path):
        for lo in range(0,65536,1024):
            if lo>max(users):return
            d=[x[(x.user_id>=lo)&(x.user_id<lo+1024)] for x in chunks(path,keys+['play_time_ms','tab'])]
            block=pd.concat(d,ignore_index=True)
            del d
            for j in range(lo,lo+1024,128):
                yield [block[(block.user_id>=j)&(block.user_id<j+128)]]
    streams=[(fallback if m['unsorted_viewers']>int(m['preceding_last_row'] is not None and m['preceding_last_row'][0]>m['first_row'][0]) else stream)(p) for p,m in zip(logs+[rand],out['order'])]

    pieces=[];same=nr=cnt=bad=exam=0
    for blocks in zip(*streams):
        frames=sum(blocks,[])
        if not frames:continue
        raw=pd.concat(frames,ignore_index=True)
        h=raw.user_id.to_numpy();t=raw.time_ms.to_numpy()
        ix=np.lexsort((t,h))
        h=h[ix];t=t[ix]
        r=raw.is_rand.to_numpy()[ix]
        starts=np.flatnonzero(np.r_[True,(h[1:]!=h[:-1])|(np.diff(t)>1800000)])
        req=np.flatnonzero(np.r_[True,(h[1:]!=h[:-1])|(t[1:]!=t[:-1])])
        alg=np.minimum.reduceat(r,req)==0
        same+=np.add.reduceat(r,req)[alg].sum().item()
        nr+=int(r.sum())
        m=np.flatnonzero(raw.video_id.to_numpy()[ix]<7583)
        ss=starts[np.searchsorted(starts,m,'right')-1]
        z=np.searchsorted(req,m,'right')-1
        prior=req[z]
        cum=np.r_[0,raw.play_time_ms.to_numpy()[ix].cumsum(dtype='int64')]
        q=raw.iloc[ix[m]][keys+['tab']].copy()
        q['pos']=(prior-ss).astype('int32')
        q['mins']=(t[m]-t[ss])/60000
        q['watched']=(cum[prior]-cum[ss])/60000
        q['same']=alg[z]
        pieces.append(q)
        if len(pieces)%40==0:print('block',len(pieces),flush=True)
    p=pd.concat(pieces,ignore_index=True)
    del pieces

    cal=[]
    for path in sorted(Q.glob('log*4_22*csv')):
        for d in chunks(path,keys+['date','hourmin']):
            cal.append(d)
    cal=pd.concat(cal,ignore_index=True).drop_duplicates(keys)
    p=p.merge(cal,on=keys,how='left',validate='m:1')
    del cal
    assert p.date.notna().all()
    dt=pd.to_datetime(p.date.astype('i4'),format='%Y%m%d')
    p['day']=(dt-pd.Timestamp('20220422')).dt.days.astype('i1')
    p['slot']=(p.hourmin//400+6*(dt.dt.dayofweek>=5)).astype('i1')
    basic=pd.read_csv(Q/'video_features_basic_pure.csv',usecols=['video_id','upload_dt'],dtype={'video_id':'int16'}).set_index('video_id')
    age=(dt-pd.to_datetime(p.video_id.map(basic.upload_dt))).dt.days
    assert age.notna().all()
    p['age']=age.clip(lower=0).astype('i4')
    def vk(d):return d.video_id.to_numpy(dtype='i8')*10000000000000+d.time_ms.to_numpy()
    h=vk(hist);h.sort()
    p['heat']=np.log1p(h.searchsorted(vk(p))-h.searchsorted(p.video_id.to_numpy(dtype='i8')*10000000000000))
    p.video_id=p.video_id.astype('i2')
    p.to_parquet(C/'pool.parquet',index=False)
    fields=['pos','mins','watched','age','slot','day','heat','same']
    g=f.merge(p[keys+fields].drop_duplicates(),on=keys,validate='m:1',how='left')
    assert g.pos.notna().all()
    rr=g[g.is_rand==1]
    emit('timing',dict(N=len(p),negative_age=(age<0).sum(),main_sampleN=len(g),main_negative_age=(pd.to_datetime(g.date,format='%Y%m%d')<pd.to_datetime(g.video_id.map(basic.upload_dt))).sum(),randomN=nr,same_request=same,share=same/nr,main_randomN=len(rr),main_same_request=rr.same.sum(),main_share=rr.same.mean()))
    return g
if 'timing' in sys.argv:session(*begin());sys.exit()
def describe(g):
    Dsc={};over={};N=len(g)
    row=g.row.to_numpy()
    group=binid[row].astype(int)+10*(row>=n)
    cnt=np.bincount(group,minlength=20)
    c=pd.factorize(author[row])[0]
    G=c.max()+1
    H=incidence(c)
    for k in ['pos','mins','watched','age','heat']:
        x=g[k].to_numpy()
        avg=np.bincount(group,x,minlength=20)/np.maximum(cnt,1)
        med=g[k].groupby(group).median().reindex(range(20),fill_value=0).to_numpy()
        sc=np.bincount(20*c+group,x-avg[group],minlength=20*G).reshape(G,20)/np.maximum(cnt,1)
        L=np.vstack([np.eye(10),np.eye(10)[4:7].mean(0)-np.eye(10)[[0,9]]])
        diff=L@(avg[10:]-avg[:10])
        se=np.linalg.norm((sc[:,10:]-sc[:,:10])@L.T,axis=0)*np.sqrt(G/(G-1)*(N-1)/(N-20))
        Dsc[k]=dict(mean=avg,median=med,diff=diff,se=se)
    emit('description',dict(N=N,G=G,counts=cnt,variables=Dsc))
    g['posbin']=np.searchsorted([1,5,10,20,40],g.pos,'right').astype('i1')
    g['agebin']=np.searchsorted([2,4,8,15,31],g.age,'right').astype('i1')
    cuts=g.heat.quantile([.2,.4,.6,.8]).to_numpy()
    g['heatbin']=np.searchsorted(cuts,g.heat).astype('i1')
    levels={}
    for k,num in [('posbin',6),('agebin',6),('slot',12),('day',17),('heatbin',5)]:
        x=g[k].to_numpy()
        if k in ['posbin','agebin','slot']:
            freq=np.bincount(group*num+x,minlength=num*20).reshape(20,num)
            mask=(freq[10:]>0)&(freq[:10]<30)
            over[k]=dict(count=freq,share=freq/np.maximum(cnt[:,None],1),flag=mask,n=mask.sum(),cells=mask.size,exposures=freq[10:][mask].sum(),fraction=freq[10:][mask].sum()/cnt[10:].sum())
        labels=[[j] for j in range(num)]
        totals=list(np.bincount(x,minlength=num))
        while len(labels)>1 and min(totals)<N*.01:
            j=next(j for j,t in enumerate(totals) if t<N*.01)
            if j==len(labels)-1 or (k=='slot' and labels[j][-1]==5 and j):j-=1
            labels[j]+=labels.pop(j+1)
            totals[j]+=totals.pop(j+1)
        levels[k]=labels
        g[k+'_m']=np.array([j for j,l in enumerate(labels) for _ in l],dtype='i1')[x]
    emit('overlap',dict(N=N,S=cnt[10:].sum(),variables=over))
    emit('binned',dict(N=N,heatcutpoints=cuts,bin_mapping=levels))
    return levels
def rankfe(graph):
    return sum(graph.shape)-connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
def batches(N):
    for j in range(0,N,12000):yield slice(j,j+12000)
def fitmodel(X,names,c,fe,target,random=False):
    N=len(c);G=c.max()+1
    K=len(names)
    gram=np.zeros((X.shape[1],)*2)
    for sl in batches(N):
        w=np.asarray(X[sl],float)
        gram+=w.T@w
    keep=list(range(K))
    def rank(j):return np.linalg.matrix_rank(gram[np.ix_(j,j)]) if j else 0
    r=rank(keep)
    if r<K and not random:
        keep=[j for j in keep if not names[j].startswith('day')]
    if rank(keep)<len(keep):
        if not smoke and not random:
            for j in range(10):
                if rank([l for l in keep if l!=j])==rank(keep):raise ValueError('collinear '+names[j])
        cand=keep;keep=[]
        for j in cand:
            if rank(keep+[j])>len(keep):keep.append(j)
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
        if random:
            m=len(L)//3
            F=np.eye(len(L));F[m:]+=np.tile(F[:m],(2,1))
            q.update(column=names,within_difference=F@beta,withinSE=np.linalg.norm(score@F.T,axis=0))
        else:
            contrast=np.eye(9)[[4,4]].copy();contrast[1,8]-=1
            d=contrast@beta
            sc=score@contrast.T
            se=np.linalg.norm(sc,axis=0)
            t=np.divide(d,se,out=np.zeros(2),where=se>0)
            q.update(diff=d,contrastSE=se,t=t,p=stdtr(G-1,-t),peak=1+np.r_[0,beta].argmax())
            scores[key]=sc
        result[key]=q
    return result,scores
def models(g,levels):
    idx,aa,bb=prune(g.row.to_numpy())
    f=g.set_index('row').loc[idx]
    c=pd.factorize(author[idx])[0]
    N=len(idx)
    z=pdesign(idx,[0,1])
    graph=project(z,aa,bb)
    fe=rankfe(graph)
    names=['S×'+str(j) for j in range(2,11)]+['S','sin','cos','weekend']
    t0,s0=fitmodel(z,names,c,fe,names[:9])
    emit('T0',t0)
    assert smoke or len(idx)!=len(rows) or np.allclose(t0['O1']['diff'],out['reconciliation1']['difference'])
    group=binid[idx]
    defs=[]
    for interaction,keys0 in [(False,['posbin','agebin','slot','day']),(True,['posbin','agebin','slot']),(False,['heatbin']),(True,['heatbin'])]:
        for k in keys0:
            for j in range(1,len(levels[k])):
                for l in (range(1,10) if interaction else [0]):
                    defs.append((k,j,l))
        if not interaction and 'day' in keys0:k1=len(defs)
        if interaction and 'slot' in keys0:k2=len(defs)
    X=np.empty((N,14+len(defs)),dtype='f4')
    X[:,:12]=z[:,:12];X[:,-2:]=z[:,-2:]
    del z
    names=names[:12]
    start=0
    for model,end in [('T1',k1),('T2',k2),('T3',len(defs))]:
        for lo in range(start,end,12):
            sub=defs[lo:min(end,lo+12)]
            w=np.empty((N,len(sub)))
            for j,(k,h,l) in enumerate(sub):
                x=f[k+'_m'].to_numpy()==h
                w[:,j]=x if l==0 else x&(group==l)
                names.append(k+str(h)+('×G'+str(l+1) if l else ''))
            project(w,aa,bb)
            X[:,12+lo:12+lo+len(sub)]=w
            del w
        start=end
        X[:,12+end:14+end]=X[:,-2:]
        ans,ss=fitmodel(X[:,:14+end],names,c,fe,names[:9])
        ans['removed']=['weekend']+ans['removed']
        emit(model,ans)
        if model=='T2':
            ratio={}
            for key in ss:
                d0=t0[key]['diff'];d2=ans[key]['diff']
                rate=1-d2/d0
                se=np.linalg.norm(s0[key]*d2/d0**2-ss[key]/d0,axis=0)
                ratio[key]=dict(difference_in_differences=d0-d2,difference_in_differencesSE=np.linalg.norm(s0[key]-ss[key],axis=0),share=rate,shareSE=se,interval=np.c_[rate-1.95996398454*se,rate+1.95996398454*se])
            emit('reduction',dict(N=N,**ratio))
            if not smoke:
                up,down=(ans['O1']['diff']>0)&(ans['O1']['p']<.025)
                emit('decision',dict(timing_shape=['undetermined','rise, no_fall','fall, no_rise','controlling_for_timing, gain_still_rises_then_falls'][int(up)+2*int(down)],timing_contribution=['negligible_timing_share','partial_timing_explanation','majority_timing_explanation'][np.searchsorted([.25,.5],ratio['O1']['share'][0],'right')]))
    del X
    q=g[g.is_rand==1]
    i,aa,bb=prune(q.row.to_numpy())
    pos=q.set_index('row').loc[i,'posbin_m'].to_numpy()
    band=np.searchsorted([3,7],binid[i],'right')
    names=[];cols=[]
    for l in range(3):
        for h in range(1,len(levels['posbin'])):
            names.append('pos'+str(h)+['','×middle','×long'][l])
            cols.append((pos==h)&((l==0)|(band==l)))
    w=np.column_stack(cols+[Y[i,0]]).astype(float)
    fe=rankfe(project(w,aa,bb))
    emit('random',fitmodel(w,names,aa,fe,names,True)[0])
    return idx,f
def run():
    g=session(*begin())
    levels=describe(g)
    idx,f=models(g,levels)
    emit('complete',dict(peak_private_bytes=psutil.Process().memory_info().peak_pagefile))
try:run()
except Exception:
    emit('stopped',traceback.format_exc())
    raise
