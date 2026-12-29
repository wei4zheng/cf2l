import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/measures/code/prepare.py Extract video statistics and count nonstandard videos.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ag import *
import tarfile
def counts():
    out={}
    ids=k.dataset('B','X1','Ya','base')[0][VIDEO_KEY]
    for label in ['Pure','1K']:
        pure=label=='Pure'
        cols=[VIDEO_KEY,'video_type']
        chunks=pd.read_csv(k.pure/'video_features_basic_pure.csv',usecols=cols,chunksize=100000) if pure else k.stream('basic',cols)
        types=pd.concat([q[q.video_type!='NORMAL'] for q in chunks]).set_index(VIDEO_KEY).video_type.fillna('missing')
        assert types.index.is_unique
        print(label,types.value_counts(),flush=True)
        z=out[label]={t:dict(videos=n,R=0,S=0,R_tab1=0,S_tab1=0) for t,n in types.value_counts().items()}
        seen={s:set() for s in ('R','S','R_tab1','S_tab1')}
        def consume(f,name):
            l='R' if 'random' in name else 'S'
            for q in pd.read_csv(f,usecols=[VIDEO_KEY,'tab'],chunksize=150000):
                s=q[VIDEO_KEY].map(types)
                for suffix,a in [('',s),('_tab1',s[q.tab==1])]:
                    seen[l+suffix].update(q.loc[a.dropna().index,VIDEO_KEY])
                    for t,n in a.value_counts().items():z[t][l+suffix]+=int(n)
        if pure:
            for p in k.pure.glob('log_*.csv'):consume(p,p.name)
        else:
            stat=[];logs=[]
            with tarfile.open(k.archive,'r|gz',bufsize=2**20) as tf:
                for m in tf:
                    name=Path(m.name).name
                    if not m.isfile() or not name.endswith('.csv'):continue
                    with tf.extractfile(m) as f:
                        class Reader:
                            def read(self,n=-1):return f.read(n)
                        if name.startswith(('log_random','log_standard')):
                            logs.append(name)
                            consume(Reader(),name)
                        if name=='video_features_statistic_1k.csv':
                            for q in pd.read_csv(Reader(),usecols=f'{VIDEO_KEY} like_cnt comment_cnt share_cnt follow_cnt show_cnt'.split(),chunksize=75000):
                                stat.append(q[q[VIDEO_KEY].isin(ids)])
            print(logs,flush=True)
            assert len(logs)==3
            q=pd.concat(stat).set_index(VIDEO_KEY).loc[ids]
            q.to_pickle(W/'cache/stat.tmp')
            (W/'cache/stat.tmp').replace(W/'cache/stat.pkl')
        for t in z:
            vids=set(types.index[types.eq(t)])
            for key,ids_seen in seen.items():z[t]['videos_'+key]=len(vids & ids_seen)
            for suffix in ('','_tab1'):
                z[t]['seen'+suffix]=len(vids & (seen['R'+suffix]|seen['S'+suffix]))
    k.save(W/'cache/counts.json',out)
if __name__=='__main__':counts()

interactions=['like','comment','share','follow']
bs=[i+'_'+m for i in interactions for m in ['total','control','rate']]+['show']
tests=[l+'capO'+str(i) for l in 'RS' for i in [2,3,4,5,9]]+bs
def prepareB():
    d,z,*_=k.dataset('B','X1','Ya','base')
    assert (len(d),d[CREATOR_KEY].nunique())==(51158,1996)
    d['twenty']=np.arange(len(d))*20//len(d)
    edges=np.r_[d.X1.quantile([0,.2,.4,.6,.75,.85,.9]),284.9,d.X1.quantile(.975)]
    d['tail']=np.searchsorted(edges,d.X1,side='right')-1
    q=pd.read_pickle(W/'cache/stat.pkl').loc[d[VIDEO_KEY]].reset_index(drop=True)
    for col in q:
        if col in d:np.testing.assert_allclose(d[col],q[col])
        else:d[col]=q[col].where(q[col]>=0)
    if small:d=k.sample_authors(d,200,seed)
    d=d.reset_index(drop=True)
    d.to_pickle(C/'B.pkl')
    save('video_sample',dict(**k.counts(d),edges=edges,columns=read(W/'results/check.json')['counts'],missing=d[q.columns].isna().sum().to_dict()))
    for key in bs+['valid']:
        if key=='show':y=d.exposure
        elif key=='valid':y=d.Yb
        else:
            i,m=key.split('_')
            a=d[i+'_cnt']
            y=a/d.show_cnt.where(d.show_cnt>=20) if m=='rate' else np.log1p(a)
        h=y.notna()
        f=d[h].reset_index(drop=True)
        z=k.encode(f,'X1',key.endswith('_control'))[0]
        put(key+'mask',h.values)
        put(key+'Z',z.values)
        put(key,y[h].to_numpy(float))
        k.save(C/(key+'.json'),list(z))
def prepareA():
    for mode in ['cap','all']:
        if small or not all((C/(l+mode+'Z.npy')).exists() for l in 'RS'):exposure(mode)
    info={}
    for l,name in zip('RS',['random','standard']):
        d=frame(l+'all')
        cols=f'{VIEWER_KEY} {VIDEO_KEY} is_click long_view play_time_ms duration_ms is_like is_comment is_forward is_follow is_hate tab'.split()
        a=pd.concat([q[(q.tab==1)&q[VIDEO_KEY].isin(d[VIDEO_KEY])] for p in sorted(k.pure.glob('log_'+name+'*')) for q in pd.read_csv(p,usecols=cols,chunksize=100000)],ignore_index=True)
        for col in cols[:3]:np.testing.assert_array_equal(a[col],d[col])
        sec=a.play_time_ms/1000
        bound=sec.quantile(.99)
        actions=a[cols[6:10]]
        info[l]=dict(**k.counts(d),cap=len(frame(l+'cap')),q99=bound,hate=a.is_hate.sum())
        for mode in ['all','cap']:
            key=l+mode
            idx=frame(key).idx.values
            for i,y in enumerate([a.is_click,a.long_view,sec.clip(upper=bound),a.play_time_ms>=a.duration_ms,*[actions[c] for c in actions],actions.max(axis=1),a.is_hate],1):
                assert y.notna().all()
                put(key+'O'+str(i),y.to_numpy(float)[idx])
    save('exposure_sample',info)
def inputs(key):
    if key in bs+['valid']:
        d=frame('B')[get(key+'mask')]
        z=get(key+'Z')
    else:
        d=frame(key[:4])
        z=get(key[:4]+'Z')
    return get(key),d.X1.to_numpy(float),z,d[CREATOR_KEY].to_numpy(float)
def test(key,learner):
    from cf2l import core
    import fast
    s=seed+tests.index(key)
    args=inputs(key)
    rows=[]
    for i,rng in enumerate(np.random.SeedSequence(s).spawn(20)):
        p=C/f'{key}_{learner}_{i}.json'
        if not p.exists():
            start=time.perf_counter()
            v=core.inverted_u_test(*args,learner=learner,n_splits=1,rngs=[rng],cut_range='auto')
            row=plans.unpack(v)[0]
            row['seconds']=time.perf_counter()-start
            k.save(p,row)
        rows.append(read(p))
    save('test_'+key+'_'+learner,dict(seed=s,n=len(args[0]),cut_range='auto',rows=rows,**plans.merge(rows)))
