import sys
if __name__ == '__main__':
    print('Usage: python analysis/replication/code/data_ah.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

from source import *
cols=f'{VIDEO_KEY} {VIEWER_KEY} date hourmin tab is_click long_view play_time_ms duration_ms is_like'.split()
def chunks(tag,l):
    if tag=='K':
        for n in sorted(ingest()):
            if n.startswith('log_'+('random' if l=='R' else 'standard')):
                for i in ingest()[n]:yield pd.read_pickle(C/(i+'.pkl'))
    else:
        for p in sorted(k.pure.glob('log_'+('random' if l=='R' else 'standard')+'*')):
            yield from pd.read_csv(p,chunksize=200000)
def base(tag):
    b=table('video_features_basic') if tag=='K' else pd.read_csv(k.pure/'video_features_basic_pure.csv',usecols=basic)
    b['X1']=b.video_duration/1000
    b['bin']=(np.searchsorted(bins[:,0],b.X1,side='right')-1).astype('int8')
    b.loc[~b.X1.between(bins[0,0],bins[-1,1]),'bin']=-1
    if tag=='P':
        a=pure().set_index(VIDEO_KEY)
        b=b.set_index(VIDEO_KEY)
        b.loc[a.index,'bin']=a.bin.astype('int8')
        b=b.reset_index()
    return b.set_index(VIDEO_KEY)
def people(tag):
    return (table('user_features') if tag=='K' else pd.read_csv(k.pure/'user_features_pure.csv',usecols=users)).set_index(VIEWER_KEY)
def sample(tag,b):
    u=people(tag)
    if smoke and tag=='K':u=u.loc[k.rng(20270701).choice(np.sort(u.index),100,replace=False)]
    a=pure()
    if smoke:a=k.sample_authors(a,300,20270702)
    normal=b.video_type.eq('NORMAL') & b.bin.ge(0) if tag=='K' else b.index.isin(a[VIDEO_KEY])
    before=b.index[normal]
    after=before.difference(pure()[VIDEO_KEY],sort=False) if tag=='K' and read(C/'identity.json')['same'] else before
    ad=b.index[(b.video_type=='AD')&(b.X1>0)]
    frames={}
    info=dict(seed=20270701 if tag=='K' else 20270702,cap_seed=20270401)
    for l in 'RS':
        rows=[]
        for q in chunks(tag,l):
            if smoke and tag=='K':q=q[q[VIEWER_KEY].isin(u.index)]
            if tag=='P' or l=='R':q=q[q.tab==1]
            rows.append(q[cols].astype(dict(zip(cols,['int32','int32','int32','int16','int8','int8','int8','int32','int32','int8']))))
        d=pd.concat(rows,ignore_index=True)
        del rows
        def count(f):
            ids=f[VIDEO_KEY].unique()
            return dict(n=len(f),users=f[VIEWER_KEY].nunique(),videos=len(ids),authors=b.loc[ids,CREATOR_KEY].nunique())
        main=d[d.tab==1]
        info[l]=dict(before=count(main[main[VIDEO_KEY].isin(before)]))
        frames[l]=main[main[VIDEO_KEY].isin(after)].reset_index(drop=True)
        info[l]['after']=count(frames[l])
        info[l]['cap']=count(k.cap(frames[l][[VIDEO_KEY,VIEWER_KEY]],20))
        if tag=='P' or l=='S':frames['ad'+l]=d[d[VIDEO_KEY].isin(ad)].reset_index(drop=True)
        if tag=='K' and l=='S':
            tabs={}
            mask=d[VIDEO_KEY].isin(after)
            for t in sorted(d.tab.unique()):
                f=d[mask & (d.tab==t)].reset_index(drop=True)
                tabs[int(t)]=dict(**count(f),click=f.is_click.mean(),zero=f.play_time_ms.eq(0).mean())
                if len(f)>=200000:frames['tab'+str(t)]=f
            info['tabs']=tabs
        del main,d
    save('sample_'+tag,info)
    return frames,u
