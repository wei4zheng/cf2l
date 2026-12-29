import sys
if __name__ == '__main__':
    print('Usage: python analysis/replication/code/analysis_ah.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

from engine import *
def exists(n):return (O/(n+'.json')).exists()
def outcomes(d,q):
    return dict(O1=d.is_click,O2=d.long_view,O3=(d.play_time_ms/1000).clip(upper=q),O4=d.play_time_ms>=d.duration_ms,like=d.is_like)
def exposure(tag,frames,b,u,keys,h=10):
    names=list(frames)
    caps={l:(d.play_time_ms/1000).quantile(.99) for l,d in frames.items()}
    for mode in ['cap','all']:
        prefix={l:f'{tag}_{l}_{mode}_' for l in names}
        if all(exists(prefix[l]+y) for l in names for y in keys) and (tag!='P' or all(exists('agree_'+l+mode) for l in names)):continue
        dfs=[k.cap(d,20) if mode=='cap' else d for d in frames.values()]
        d=pd.concat(dfs,ignore_index=True)
        D=Design(d,b,u)
        start=0
        for l,f in zip(names,dfs):
            idx=np.arange(start,start+len(f))
            start+=len(f)
            if tag=='P':
                flag=f.play_time_ms.gt(7000).astype(int)
                t=pd.DataFrame(dict(seven=flag,click=f.is_click,agree=flag.eq(f.is_click).astype(int)))
                save('agree_'+l+mode,dict(n=len(f),cap_seed=20270401,**t.groupby(D.bin[idx]).mean().reindex(range(10)).to_dict('list')))
            y=outcomes(f,caps[l])
            Y=np.column_stack([y[q] for q in keys]).astype(float)
            author=D.auth[idx]
            c=author if tag=='P' else f[VIEWER_KEY].values
            rec=compute(D,idx,Y,c,h,None if tag=='P' else author)
            for key,r in zip(keys,rec):
                r.update(q99=caps[l],cluster='creator' if tag=='P' else 'viewer',bins=h)
                save(prefix[l]+key,r)
            print(tag,l,mode,len(f),flush=True)
            del Y,y,idx,author,c
        del D,d,dfs
def platform(tag,v,stats,h=10,extra=False):
    v=v.copy()
    for col in stat[1:]:
        a=stats[col].reindex(v.index)
        v[col]=a.where(a>=0)
    counts=['valid_play','like'] if h==5 else ['valid_play','long_time_play','complete_play','play']
    for key in ['show']+counts:
        name=f'video_{tag}_{key}'
        if exists(name):continue
        y=np.log1p(v.show_cnt) if key=='show' else v[key+'_cnt']/v.show_cnt.where(v.show_cnt>=20)
        f=v[y.notna()]
        D=Design(f.reset_index(),f,extra=extra)
        r=compute(D,np.arange(len(f)),y.dropna().to_numpy(float)[:,None],D.auth,h,rawonly=h==5)[0]
        save(name,dict(**r,bins=h,cluster='creator',source_n=len(v)))
def adpure(b,frames):
    v=b[b.video_type=='AD']
    assert len(v)==76
    threshold=v.X1.median()
    mask=(v.X1>threshold).values
    weights=k.rng(20270705).multinomial(76,np.ones(76)/76,size=500)
    out=dict(seed=20270705,median=threshold,short=(~mask).sum(),long=mask.sum())
    diffs=[]
    for l in 'RS':
        d=frames['ad'+l]
        cap=(d.play_time_ms/1000).quantile(.99)
        y=pd.DataFrame(outcomes(d,cap))[['O1','O3','O4']].astype(float)
        y['n']=1.
        a=y.groupby(d[VIDEO_KEY]).sum().reindex(v.index,fill_value=0).values
        r=out[l]=dict(q99=cap)
        means=[]
        for name,m in [('short',~mask),('long',mask)]:
            total=np.vstack([a[m].sum(0),weights[:,m]@a[m]])
            avg=np.divide(total[:,:3],total[:,3:],out=np.full_like(total[:,:3],np.nan),where=total[:,3:]>0)
            means.append(avg)
            r[name]=dict(n=int(total[0,3]),means=avg[0])
        diffs.append(means[1]-means[0])
    diff=diffs[1]-diffs[0]
    ok=diff[1:][np.isfinite(diff[1:]).all(1)]
    save('adpure',dict(**out,difference=diff[0],valid=len(ok),invalid=500-len(ok),interval=np.quantile(ok,[.025,.975],axis=0) if len(ok) else None))
def run_tag(tag,job):
    b=base(tag)
    frames,u=sample(tag,b)
    job(tag,exposure,tag,{l:frames.pop(l) for l in 'RS'},b,u,['O1','O2','O3','O4'])
    if tag=='P':
        job('adpure',adpure,b,frames)
        v=pure()
        if smoke:v=k.sample_authors(v,300,20270702)
        save('platform_P',dict(source=6786,selected=len(v),authors=v[CREATOR_KEY].nunique()))
        job('video_P',platform,'P',b.loc[v[VIDEO_KEY]],pd.read_csv(k.pure/'video_features_statistic_pure.csv',usecols=stat).set_index(VIDEO_KEY))
        return
    for name in list(frames):
        if name.startswith('tab'):job(name,exposure,name,dict(S=frames.pop(name)),b,u,['O1','O3'])
    stats=table('video_features_statistic').set_index(VIDEO_KEY)
    v=pd.read_pickle(A/'B.pkl').set_index(VIDEO_KEY)
    assert len(v)==51158
    np.testing.assert_array_equal(v.X1,b.loc[v.index,'X1'])
    v['bin']=b.loc[v.index,'bin']
    v=v[v.bin>=0]
    save('platform_K',dict(source=51158,selected=len(v),authors=v[CREATOR_KEY].nunique()))
    for extra,name in enumerate(['K','Kextra']):job('video_'+name,platform,name,v,stats,10,bool(extra))
    for tag in ['ad','adRange']:
        v=b[(b.video_type=='AD')&(b.X1>0)]
        if tag=='adRange':v=v[v.bin>=0]
        v=v.reset_index().sort_values(['X1',VIDEO_KEY]).set_index(VIDEO_KEY)
        v['bin']=np.arange(len(v))*5//len(v)
        d=frames['adS']
        d=d[d[VIDEO_KEY].isin(v.index)]
        seen=v.loc[d[VIDEO_KEY].unique()]
        q=[.01,.1,.25,.5,.75,.9,.99]
        save(tag+'_duration',dict(n=len(v),seen=len(seen),q=q,all=v.X1.quantile(q).values,S=seen.X1.quantile(q).values,bins=v.groupby('bin').X1.agg(['min','max']).values))
        for suffix,f in [('tab1',d[d.tab==1]),('allTabs',d)]:
            job(tag+suffix,exposure,tag+suffix,dict(S=f.reset_index(drop=True)),v,u,['O1','O3','O4','like'],5)
        job('video_'+tag,platform,tag,v,stats,5)
