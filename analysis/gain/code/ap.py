"""Build taste fit and estimate full-period recommendation gains."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'ap.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Build taste fit and estimate full-period recommendation gains.\nUsage: python ap.py gate | prep | run [--smoke]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from pathlib import Path
import os,sys,time,json,pickle,gc
W=Path(__file__).resolve().parents[1]
C=W/'cache'
AI=W.parent/'fixed_effects'
sys.path.insert(0,str(AI/'code'))
sys.dont_write_bytecode=True
os.environ['NUMBA_CACHE_DIR']=str(C/'numba')
import local as l
os.environ['NUMBA_CACHE_DIR']=str(C/'numba')
import fit as f
import data
np,pd,k=l.np,l.pd,l.k
from threadpoolctl import threadpool_limits
limits=threadpool_limits(1)
keys=['O1']+['G'+str(i) for i in range(1,8)]
def sample(small,mode):
    data.O=AI/('results_smoke' if small else 'results')
    assert (data.C/(data.O.name+'P'+mode+'.pkl')).is_file()
    D,u,v,Y,n,_,_=data.dataset('P',mode)
    return D,u,v,Y[:,0:1].astype(float),n,_,['O1']
def p2(d,rows=None):
    r=f.fit(d,'P2',f.indexes(d,'P2') if rows is None else rows)
    assert r['meta']['status']=='converged'
    return r
def gate():
    for small in [True,False]:
        d=sample(small,'all')
        r=p2(d)
        x=r['results']['O1']['beta'][5]*100
        print(small,x,r['meta']['n'],flush=True)
        if not small:assert abs(x-10.58)<.01
        k.save(C/('gate'+str(small)+'.json'),r)
        del d
if __name__=='__main__' and 'gate' in sys.argv:gate()
def categories():
    path=C/'category.pkl'
    if path.exists():return pd.read_pickle(path)
    col='first_level_category_id'
    main=l.pure().set_index('video_id')
    pool=pd.Index(pd.read_csv(k.pure/'video_features_basic_pure.csv',usecols=['video_id']).video_id)
    assert len(pool)==7583 and pool.is_unique
    known=pd.to_numeric(main[col],errors='coerce').replace(-124,np.nan).dropna()
    rows=[]
    with pd.read_csv(k.data/'kuairand_video_categories.csv',usecols=['final_video_id',col],chunksize=200000) as it:
        for q in it:
            rows.append(q[q.final_video_id.isin(pool)].copy())
            if sum(map(len,rows))==len(pool):break
    ext=pd.concat(rows).set_index('final_video_id')[col].replace(-124,np.nan)
    same=ext.index.is_unique and int(known.eq(ext.reindex(known.index)).sum())
    ok=same==len(known)>0
    cat=known.reindex(pool)
    if ok:cat=cat.fillna(ext)
    info=dict(pool=len(pool),matched=len(ext),known=len(known),equal=same,verified=ok,available=cat.count(),missing=cat.isna().sum())
    base=pd.read_csv(k.pure/'log_standard_4_08_to_4_21_pure.csv',usecols=['tab','video_id','user_id'])
    base=base[base.tab==1].copy()
    base['cat']=base.video_id.map(cat)
    nu=base.user_id.value_counts()
    pc=base.cat.value_counts()/len(base)
    nuc=base.groupby(['user_id','cat']).size()
    info.update(base=len(base),base_missing=base.cat.isna().sum(),base_users=len(nu),base_under20=(nu<20).sum())
    print(info)
    result=(cat,nu,pc,nuc,info)
    pd.to_pickle(result,path)
    return result
def prepare(small):
    path=C/('inputs'+str(small)+'.pkl')
    if path.exists():return pd.read_pickle(path)
    cat,nu,pc,nuc,info=categories()
    allD=sample(small,'all')
    ds={'all':allD,'cap':sample(small,'cap')}
    valid=pd.Index(pd.unique(allD[2]))
    obs={}
    fields='user_id video_id date tab is_click long_view play_time_ms duration_ms is_like comment_stay_time is_profile_enter is_hate is_follow is_comment is_forward'.split()
    for src in ['random','standard']:
        blocks=[]
        for file in sorted(k.pure.glob('log_'+src+'*')):
            for q in pd.read_csv(file,usecols=fields,chunksize=200000):
                blocks.append(q[(q.tab==1)&q.video_id.isin(valid)].copy())
        q=pd.concat(blocks,ignore_index=True)
        assert not q.isna().any().any()
        q['G2']=q.play_time_ms>=q.duration_ms
        q['G4']=q.comment_stay_time>0
        q['G7']=q[['is_like','is_follow','is_comment','is_forward','is_profile_enter','G4']].any(axis=1)
        obs[src]=q['user_id video_id date is_click long_view G2 is_like G4 is_profile_enter is_hate G7'.split()]
    out={}
    us=pd.Index(pd.unique(allD[1]))
    info.update(users=len(us),removed=(nu.reindex(us,fill_value=0)<20).sum(),videos=len(valid),authors=len(pd.unique(allD[0].auth)))
    assert info['authors']==300 if small else len(valid)==6786
    for mode,(D,u,v,y,n,_,_) in ds.items():
        d=pd.concat([a if mode=='all' else k.cap(a,20) for a in obs.values()],ignore_index=True)
        np.testing.assert_array_equal(u,d.user_id)
        np.testing.assert_array_equal(v,d.video_id)
        np.testing.assert_array_equal(y.ravel(),d.is_click)
        Y=d.iloc[:,3:].to_numpy('int8')
        assert np.isin(Y,[0,1]).all()
        cats=d.video_id.map(cat)
        N=d.user_id.map(nu).to_numpy()
        P=cats.map(pc).to_numpy()
        counts=nuc.reindex(pd.MultiIndex.from_arrays([u,cats]),fill_value=0).to_numpy()
        x=np.log((counts+10*P)/(N+10))-np.log(P)
        ok=(N>=20)&np.isfinite(x)
        if mode=='all':ref=np.sort(x[:n][ok[:n]])
        M=np.full(len(x),np.nan)
        M[ok]=(ref.searchsorted(x[ok])+ref.searchsorted(x[ok],'right'))/(2*len(ref))
        info[mode]=dict(R=n,S=len(v)-n,available_R=ok[:n].sum(),available_S=ok[n:].sum(),base_overlap_S=(d.date.iloc[n:]<=20220421).sum(),available_overlap_S=((d.date.to_numpy()[n:]<=20220421)&ok[n:]).sum())
        out[mode]=(Y,M)
    print(info)
    pd.to_pickle((out,info),path)
    return out,info
if __name__=='__main__' and 'prep' in sys.argv:
    assert (C/'gateFalse.json').exists()
    prepare(True)
def holm(tests):
    h=0.
    for j,t in enumerate(sorted(tests,key=lambda a:a['p'])):
        h=max(h,min(1.,(len(tests)-j)*t['p']))
        t['holm']=h
        t['pass']=bool(t['diff']>0 and h<.025)
def gains(d,Y):
    D,u,v,_,n,c,_=d
    res=p2((D,u,v,Y,n,c,keys))
    t=res['results']
    for a in t.values():
        a['low']=f.difference(a['beta'],a['cov'],0,9,res['meta']['G']-1)
        for name in ['beta','se']:a[name]*=100
        a['cov']*=10000
        for name in ['six1','six10','low','peak1','peak10']:
            for field in ['diff','se']:a[name][field]*=100
    for name in ['six1','six10','low']:holm([t[i][name] for i in keys[1:]])
    for i in keys[1:]:
        a=t[i]
        a['rule']=('rise_then_fall' if a['six10']['pass'] else 'rise, no_fall') if a['six1']['pass'] else ('fall_only' if a['low']['pass'] else 'undetermined')
    z=D.bin.astype(int)+10*(np.arange(len(u))>=n)
    N=np.bincount(z)
    avg=np.array([np.bincount(z,w)/N for w in Y.T])
    res['counts']=N
    for a,(R,S) in zip(t.values(),zip(avg[:,:10],avg[:,10:])):
        a.update(R=R*100,S=S*100,ratio=[s/r if r else None for r,s in zip(R,S)])
    return res
def linear(b,V,w,df):
    val=w@b
    se=np.sqrt(w@V@w)
    assert se>0
    return dict(diff=val,se=se,t=val/se,p=l.stdtr(df,-val/se))
def contrasts(b,V,G):
    mid=np.eye(10)[4:7].mean(0)
    pair=[linear(b,V,mid-w,G-1) for w in np.eye(10)[[0,9]]]
    holm(pair)
    return pair
def shape(label,pair):
    return label+['no_duration_pattern','rise_only','fall_only','rise_then_fall'][pair[0]['pass']+2*pair[1]['pass']]
def demean(z,g):
    z-=z.mean(0)
    step,err=f.sweep(z,np.r_[0,np.bincount(g[1]).cumsum()],g[0],np.bincount(g[0]),True)
    if not err<1e-8:raise ArithmeticError(('not_converged',step,err))
    return step,err
def L1(d,M,S=False):
    D,u,v,y,n,_,_=d
    rows=np.flatnonzero(np.isfinite(M)&((np.arange(len(u))>=n)==S))
    i,g=f.prune(d,'P2',rows)
    z=np.empty((len(i),11))
    z[:,:10]=np.eye(10)[D.bin[i]]*M[i,None]
    z[:,10]=y[i,0]
    step,err=demean(z,g)
    meta=dict(n=len(i),removed=len(rows)-len(i),ny=1,fe_rank=f.degrees(g)[0],rounds=step,error=err)
    pool=np.column_stack([z[:,:10].sum(1),z[:,10]])
    bp,sp=f.regress(pool,g[0],meta.copy())
    b,s=f.regress(z,g[0],meta)
    assert meta['x_rank']==10
    b=b.ravel()*100
    s=s[0]*100
    V=s.T@s
    G=meta['G']
    N=np.bincount(D.bin[i])
    avg=np.bincount(D.bin[i],y[i,0])/N*100
    r=b/avg
    Vr=V/np.outer(avg,avg)
    w=np.arange(10)-4.5
    return dict(meta=meta,N=N,mean=avg,beta=b,se=np.sqrt(V.diagonal()),cov=V,pair=contrasts(b,V,G),relative=r,relative_pair=contrasts(r,Vr,G),trend=linear(b,V,w/(w@w),G-1),pool=bp.item()*100,pool_se=np.linalg.norm(sp)*100,t=bp.item()/np.linalg.norm(sp))
def cells(d,M,authors):
    D,u,v,y,n,_,_=d
    i=np.flatnonzero(np.isfinite(M))
    j=authors.get_indexer(D.auth[i])*20+D.bin[i]+10*(i>=n)
    return [np.bincount(j,weights=w,minlength=len(authors)*20).reshape(-1,20) for w in [None,M[i]]]
def L2(count,sumM):
    N=count.sum(0)
    avg=sumM.sum(0)/N
    G=(count.sum(1)>0).sum()
    n=N.sum()
    s=(sumM-count*avg)/N*np.sqrt(G/(G-1)*(n-1)/(n-20))
    s=s[:,10:]-s[:,:10]
    V=s.T@s
    b=avg[10:]-avg[:10]
    return dict(n=n,G=G,N=N,R=avg[:10],S=avg[10:],beta=b,se=np.sqrt(V.diagonal()),cov=V,pair=contrasts(b,V,G))
def bootstrap(d,M,authors,cell,path):
    D,u,v,y,n,_,_=d
    base=np.flatnonzero(np.isfinite(M[:n]))
    a=authors.get_indexer(D.auth[base])
    rng=np.random.default_rng(20270803)
    B=len(authors)
    save=[]
    start=time.time()
    for r in range(300):
        freq=np.bincount(rng.integers(B,size=B),minlength=B)
        rows=np.repeat(base,freq[a])
        i,g=f.prune(d,'P2',rows)
        z=np.empty((len(i),11))
        z[:,:10]=np.eye(10)[D.bin[i]]*M[i,None]
        z[:,10]=y[i,0]
        step,err=demean(z,g)
        X=z[:,:10]
        sd=X.std(0)
        X/=sd
        gram=X.T@X
        assert np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)==10
        b=(np.linalg.pinv(gram,hermitian=True,rcond=1e-12)@(X.T@z[:,10]))/sd*100
        N=freq@cell[0]
        assert N.min()>0
        m=(freq@cell[1])/N
        save.append(dict(beta=b,delta=m[10:]-m[:10],n=len(i),n_cap=N.sum(),step=step,error=err))
        if r in [0,9] or (r+1)%25==0:
            k.save(path,save)
            print('boot',r+1,round(time.time()-start,1))
    return np.array([a['beta']*a['delta'] for a in save])
def decompose(x,y,den,boot):
    b=x['beta']*y['beta']
    def gaps(t):return t[...,5,None]-t[...,[0,9]]
    gap=gaps(den)
    pct=gaps(b)/gap*100
    def ci(v):return np.percentile(v,[2.5,97.5],axis=0).T
    return dict(beta=b,ci=ci(boot),diff=gaps(b),actual=gap,pct=pct,interval=ci(gaps(boot)/gap*100),draws=len(boot))
def rules(res):
    a,b,c=[res[i] for i in ['L1','L2','L3']]
    passed=a['t']>5
    lo,hi=c['interval'][0]
    return dict(G={i:res['all']['results'][i]['rule'] for i in keys[1:]},fit_signal='informative_fit' if passed else 'failed',effect_shape=shape('leverage',a['pair']) if passed else 'undetermined',fit_accuracy=shape('accuracy',b['pair']) if passed else 'undetermined',explained_share=('partial_taste_explanation(met)' if c['pct'][0]>=30 and (lo>0 or hi<0) else 'not_met') if passed else 'undetermined')
def tolerance(d):
    D,u,v,y,n,_,_=d
    table=l.pure().set_index('video_id').X1
    h=table.reindex(v[:n]).to_numpy()>table.median()
    a=pd.DataFrame(dict(u=u[:n],h=h,y=y[:n,0])).groupby(['u','h']).y.agg(['mean','size']).unstack()
    A=(a['mean'][True]-a['mean'][False]).where(a['size'].ge(10).all(axis=1))
    val=A.reindex(u[:n]).to_numpy()
    i,g=f.prune(d,'P2',np.flatnonzero(np.isfinite(val)))
    z=np.eye(10)[D.bin[i]]*val[i,None]
    assert not f.varying(z.sum(1),g[0])
    demean(z,g)
    gram=z.T@z
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    assert rank<10
    return dict(median=table.median(),users=A.count(),n=len(i),rank=rank,error='pooled_and_sum_absorbed_by_viewer_effects, not_estimated')
def heat(d):
    D,u,v,y,n,_,_=d
    stat=pd.read_csv(k.pure/'video_features_statistic_pure.csv',usecols=['video_id','show_cnt']).set_index('video_id')
    tab=stat.loc[pd.unique(v)].reset_index().sort_values(['show_cnt','video_id'])
    assert tab.show_cnt.notna().all() and tab.video_id.is_unique
    tab['heat']=np.arange(len(tab))*5//len(tab)
    h=tab.set_index('video_id').heat.reindex(v).to_numpy()
    out=[]
    for j in range(5):
        a=tab[tab.heat==j]
        m=p2(d,np.flatnonzero(h==j))
        out.append(dict(lo=a.show_cnt.min(),hi=a.show_cnt.max(),videos=len(a),meta=m['meta'],estimate=m['results']['O1']))
    import within
    original=within.columns
    def more(data,model,i):
        yield from original(data,model,i)
        for j in range(1,5):yield 'heat'+str(j+1),(h[i]==j)&(i>=n)
    within.columns=more
    try:adj=p2(d)
    finally:within.columns=original
    return dict(groups=out,adjusted=adj)
def run(small):
    O=W/('results_smoke' if small else 'results')
    assert abs(l.read(C/'gateFalse.json')['results']['O1']['beta'][5]*100-10.58)<.01
    if not small:assert (W/'results_smoke/results.json').exists()
    inputs,info=prepare(small)
    ds={t:sample(small,t) for t in inputs}
    r=dict(info=info,bins=l.bins,gate=l.read(C/('gate'+str(small)+'.json')),plan='Thresholds set before the results were known.')
    for mode,d in ds.items():
        print('G',mode)
        r[mode]=gains(d,inputs[mode][0])
    np.testing.assert_allclose(r['all']['results']['O1']['beta'],np.array(r['gate']['results']['O1']['beta'])*100,atol=1e-7)
    d=ds['all']
    M=inputs['all'][1]
    authors=pd.Index(np.unique(d[0].auth))
    print('L1 L2')
    r['L1']=L1(d,M)
    cell=cells(ds['cap'],inputs['cap'][1],authors)
    r['L2']=L2(*cell)
    k.save(O/'stage.json',r)
    print('L3')
    boot=bootstrap(d,M,authors,cell,O/'bootstrap.json')
    r['L3']=decompose(r['L1'],r['L2'],r['all']['results']['O1']['beta'],boot)
    r['rules']=rules(r)
    k.save(O/'stage.json',r)
    print('explore')
    r['tolerance']=tolerance(d)
    r['algorithm']=L1(d,M,True)
    r['heat']=heat(d)
    r['heat']['change']=100*r['heat']['adjusted']['results']['O1']['beta']-r['all']['results']['O1']['beta']
    k.save(O/'results.json',r)
    print(r['rules'])
if __name__=='__main__' and 'run' in sys.argv:run('--smoke' in sys.argv)
