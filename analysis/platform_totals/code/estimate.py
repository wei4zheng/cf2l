import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python estimate.py    Estimate monthly outcomes.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import Design,compute
from analysis_ag import *
import psutil
actions=['like','comment','share','follow']
def samples(out):
    collect()
    v=pd.read_pickle(C/'basic.pkl')
    a=k.design(pd.read_pickle(A/'largeA.pkl'),'X1',10)[0]
    assert len(a)==6786
    p=pd.read_csv(k.pure/'video_features_basic_pure.csv').set_index('video_id').loc[a.video_id]
    p['X1']=p.video_duration/1000
    p['bin']=a.bin.values
    def convert(q,tag):
        assert q.counts.gt(0).all() and q[cols].notna().all().all()
        x=q[cols].mul(q.counts,axis=0)
        err=(x-x.round()).abs().max()
        k.save(out/(tag+'_error.json'),err.to_dict())
        assert err.max()<1e-4,err
        q[cols]=x.round().astype('int64')
        return q
    q=convert(pd.read_pickle(C/'raw.pkl'),'K')
    v=v.merge(q,how='left',validate='1:1')
    assert v.counts.notna().all()
    q=pd.read_csv(k.pure/'video_features_statistic_pure.csv',usecols=['video_id','counts']+cols).set_index('video_id').loc[p.index]
    p=p.join(convert(q,'P'))
    v['upload_dt']=pd.to_datetime(v.upload_dt.astype(str),errors='coerce')
    v=k.cap(k.history(v),30,'author_id',20270402)
    reference=pd.read_pickle(A/'s2_2000.pkl')
    np.testing.assert_array_equal(v.video_id,reference.video_id)
    for col in ['age','X1','X2','topics','cover_len','first_level_category_id']:v[col]=reference[col]
    d=k.design(v.dropna(subset=['like_cnt']),'X1',10)[0].reset_index(drop=True)
    np.testing.assert_array_equal(d.video_id,pd.read_pickle(S/'measures/cache/full/B.pkl').video_id)
    assert (len(d),d.author_id.nunique())==(51158,1996)
    d['exposure']=np.log1p(d.show_cnt)
    d['twenty']=np.arange(len(d))*20//len(d)
    edges=np.r_[d.X1.quantile([0,.2,.4,.6,.75,.85,.9]),284.9,d.X1.quantile(.975)]
    d['tail']=np.searchsorted(edges,d.X1,side='right')-1
    b=a.groupby('bin').X1.agg(['min','max']).values
    h=d[d.X1.between(b[0,0],b[-1,1])].set_index('video_id').copy()
    h['bin']=np.searchsorted(b[:,0],h.X1,side='right')-1
    assert len(h)==50233
    return d,p,h,edges
def platform(v,key):
    y=np.log1p(v.show_cnt) if key=='show' else v[key+'_cnt']/v.show_cnt.where(v.show_cnt>=20)
    f=v[y.notna()]
    D=Design(f.reset_index(),f)
    r=compute(D,np.arange(len(f)),y.dropna().to_numpy(float)[:,None],D.auth,10)[0]
    return dict(n=len(f),mean=r['mean'],**{i:r['test'][i] for i in ['p_first','p_last','shape']})
def model(d,key):
    i,_,mode=key.partition('_') if key!='valid_play' else (key,'','rate')
    y=np.log(d.counts) if i=='counts' else np.log1p(d[i+'_cnt'])
    if mode=='rate' or i=='valid_play':y=d[i+'_cnt']/d.show_cnt.where(d.show_cnt>=20)
    f=d[y.notna()].reset_index(drop=True)
    y=y.dropna().to_numpy(float)
    c=f.author_id.values
    z=k.encode(f,'X1',mode=='control')[0]
    r=dict(n=len(f))
    if key in ['like_total','show','valid_play','counts']:
        for fe in ([False] if key=='counts' else [False,True]):
            X=matrix(f,z.loc[:,[n for n in z if not(fe and n.startswith('past_'))]].values)
            Y=y
            if fe:
                a=pd.DataFrame(np.c_[X,y])
                a=(a-a.groupby(c).transform('mean')).values
                X,Y=a[:,:-1],a[:,-1]
            t=fit(X,Y,c,fe=len(np.unique(c)) if fe else 0)[0]
            j=t['beta'][:10].argmax()
            r['FE' if fe else 'base']=dict(beta=t['beta'][:10],mean=t['mean'],peak=j+1,first=delta(t,j,0),last=delta(t,j,9))
    if key in ['counts','valid_play']:return r
    m=fit(np.c_[np.eye(20)[f.twenty],z],y,c,20)[0]
    X=np.c_[np.eye(9)[f['tail']],tail_controls(f,mode=='control')]
    t=fit(X,y,c,9,True)[0]
    r.update(mean=m['mean'],se=m['se'],contrast=delta(t,8,7))
    if mode=='total' and abs(r['contrast']['t'])>=1.96:
        X=np.c_[np.eye(9)[f['tail']],tail_controls(f,True)]
        r['ci']=boot(X,y,c,X.shape[1]-1,8,7,True)['ci']
    return r
def estimate():
    out=C/'month'
    out.mkdir(exist_ok=True)
    d,p,h,edges=samples(out)
    def job(n,fn,*args):
        path=out/(n+'.json')
        if not path.exists():
            k.save(path,fn(*args))
            print(n,psutil.Process().memory_info().rss//2**20,flush=True)
        return read(path)
    R=dict(edges=edges,desc={},platform={},counts={},tail_n=d['tail'].value_counts().to_dict())
    for i in ['X1']+actions+['show']:
        a=d.X1 if i=='X1' else np.log1p(d[i+'_cnt'])
        R['desc'][i]=[a.count(),a.mean(),a.std(),a.median()]
    for tag,v in [('P',p),('K',h)]:
        R['counts'][tag]=(p if tag=='P' else d).counts.quantile([.01,.25,.5,.75,.99]).to_dict()
        for i in ['valid_play','long_time_play','complete_play','play','show']:
            n=tag+'_'+i
            R['platform'][n]=job(n,platform,v,i)
    for key in [i+'_'+m for i in actions for m in ['total','control','rate']]+['show','valid_play']+['counts_log']:
        R[key]=job(key,model,d,'counts' if key=='counts_log' else key)
    for i in actions:
        a=R[i+'_total']
        if 'ci' in a:a['attenuation']=1-R[i+'_control']['contrast']['diff']/a['contrast']['diff']
    k.save(out/'all.json',R)
    return read(out/'all.json')
if __name__=='__main__':estimate()