"""Align video metadata and recover the common-period sample."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'gate.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Align video metadata and recover the common-period sample.\nUsage: python gate.py')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import os,sys,json,re
from pathlib import Path
assert sys.flags.isolated
sys.dont_write_bytecode=True
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='1'
W=Path(__file__).resolve().parents[1]
C=W/'cache'
os.environ['TMP']=os.environ['TEMP']=str(C)
import numpy as np,pandas as pd
from scipy import sparse,stats
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits,threadpool_info
limits=threadpool_limits(1)
assert all(p['num_threads']==1 for p in threadpool_info())
K=W.parents[1]/'data/KuaiRand'
P=K/'Pure/KuaiRand-Pure/data'
def save(path,r):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False,indent=2),'utf8')
    tmp.replace(path)
def check():
    cap,cat=[pd.read_csv(K/f'kuairand_video_{t}.csv',nrows=7583) for t in ['captions','categories']]
    b=pd.read_csv(P/'video_features_basic_pure.csv').set_index('video_id',verify_integrity=True)
    ids=np.arange(7583)
    d=pd.to_numeric(cap.duration,errors='coerce')
    v=b.video_duration.reindex(ids)
    r=dict(captionID=sum(cap.final_video_id==ids),categoryID=sum(cat.final_video_id==ids),same=sum(cap.final_video_id==cat.final_video_id),pure=sum(pd.Index(ids).isin(b.index)),both=sum(d.notna()&v.notna()),equal=sum(d==v))
    print(r,flush=True)
    save(C/'check.json',r)
    assert list(r.values())==[7583]*4+[7263]*2
    return cap,cat,b,r
def fe(d,keys):
    i=np.arange(len(d))
    arrays=[pd.factorize(d[key])[0] for key in keys]
    while True:
        n=len(i)
        for x in arrays:
            g=x[i]
            i=i[np.bincount(g)[g]>1]
        if n==len(i):break
    return d.iloc[i].reset_index(drop=True),[pd.factorize(x[i])[0].astype('int32') for x in arrays]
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
    return step,err,cross

def absorb(z,g):
    if len(g)==1:
        H=incidence(g[0])
        z-=((H@z)/np.diff(H.indptr)[:,None])[g[0]]
        return H.shape[0]
    step,err,graph=project(z,*g)
    nc=connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
    return sum(graph.shape)-nc
def timeX(d):
    a=(d.hourmin.to_numpy()//100)*np.pi/12
    return np.column_stack([np.sin(a),np.cos(a),pd.to_datetime(d.date,format='%Y%m%d').dt.dayofweek>=5])
Y='is_click long_view is_like is_follow is_profile_enter Y6'.split()
def run():
    cap,cat,b,r=check()
    normal=pd.read_pickle(W.parent/'kuai/cache/largeA.pkl')[['video_id','X1']]
    normal=normal[normal.X1.between(*normal.X1.quantile([.01,.99]))].sort_values(['X1','video_id']).set_index('video_id')
    normal['video_duration']=b.video_duration
    b=b[b.index.isin(normal.index)|(b.video_duration.between(8000,510000)&b.video_type.isin(['NORMAL','AD']))].copy()
    normal['bin']=np.arange(len(normal))*10//len(normal)
    bounds=normal.groupby('bin').video_duration.min().to_numpy()
    b['bin']=np.searchsorted(bounds,b.video_duration,side='right')-1
    b.loc[normal.index,'bin']=normal.bin
    cols='video_id user_id date hourmin tab comment_stay_time'.split()+Y[:5]
    frames=[]
    for s,t in enumerate(['random','standard']):
        for x in pd.read_csv(P/f'log_{t}_4_22_to_5_08_pure.csv',usecols=cols,chunksize=200000):
            x=x[x.tab.eq(1)&x.video_id.isin(b.index)&x.date.between(20220422,20220508)].copy()
            x['S']=s
            x['Y6']=x.pop('comment_stay_time')>0
            frames.append(x.drop(columns='tab').astype('int32'))
    log=pd.concat(frames,ignore_index=True)
    log['AD']=log.video_id.map(b.video_type).eq('AD')
    log['bin']=log.video_id.map(b.bin)
    R,S=[pd.Index(log.video_id[(log.S==s)&~log.AD].unique()) for s in [0,1]]
    log['both']=log.video_id.isin(R.intersection(S).intersection(normal.index))
    R=R.intersection(b.index[b.video_duration.between(8000,510000)])
    d=log[log.both]
    r.update(videos=d.video_id.nunique(),R=sum(d.S==0),S=sum(d.S==1),normal=len(normal),bins=bounds)
    print(r,flush=True)
    save(C/'check.json',r)
    assert (r['videos'],r['R'],r['S'],len(normal))==(5465,861598,211807,6786)
    d,g=fe(d,['user_id','video_id'])
    z=np.column_stack([d.S.to_numpy()[:,None]*(d.bin.to_numpy()[:,None]==np.arange(1,10)),d.S,timeX(d),d.is_click])
    rank=absorb(z,g)
    x=z[:,:13]
    beta=np.linalg.solve(x.T@x,x.T@z[:,13])*100
    r.update(P2=beta[4],N=len(d),rank=rank)
    print(r,flush=True)
    save(C/'check.json',r)
    assert abs(beta[4]-8.9746)<.01
    authors=np.random.default_rng(20270601).permutation(np.unique(b.loc[R,'author_id']))
    split=pd.DataFrame(dict(author_id=authors,half=np.where(np.arange(len(authors))<len(authors)//2,'D','C')))
    split.to_csv(C/'split.csv',index=False)
    b['random']=b.index.isin(R)
    b['both']=b.index.isin(d.video_id)
    b=b[b.random|b.both|b.index.isin(log.video_id[log.AD])].copy()
    assert b.index.isin(cap.index).all()
    D=b.index[b.random & b.author_id.isin(authors[:len(authors)//2])]
    b['show_cnt']=pd.read_csv(P/'video_features_statistic_pure.csv',usecols=['video_id','show_cnt']).set_index('video_id').show_cnt.loc[D]
    b=b.join(cap[['caption','show_cover_text']]).join(cat[['first_level_category_id','first_level_category_name']])
    pd.to_pickle(b,C/'video.pkl')
    assert b.loc[D,'show_cnt'].notna().all() and b.show_cnt.count()==len(D)

if __name__=='__main__':run()
