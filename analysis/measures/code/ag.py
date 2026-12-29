import sys
if __name__ == '__main__':
    print('Usage: python analysis/measures/code/ag.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

import sys,os,time,json,psutil
from pathlib import Path
sys.dont_write_bytecode=True
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W.parent/'kuai/code'),str(W.parent/'splits/code')]
import run as k
import plans
k.smoke=False
np,pd=k.np,k.pd
seed=20270601
small='--smoke' in sys.argv
O=W/('results_smoke' if small else 'results')
C=W/'cache'/('smoke' if small else 'full')
C.mkdir(exist_ok=True,parents=True)
O.mkdir(exist_ok=True)
k.out=O
read=plans.read
def save(name,obj): k.save(O/(name+'.json'),obj)
def put(name,a):
    p=C/(name+'.npy')
    with p.with_suffix('.tmp').open('wb') as f:np.save(f,a,allow_pickle=False)
    p.with_suffix('.tmp').replace(p)
def get(name):return np.load(C/(name+'.npy'),mmap_mode='r')
def videos():
    v=k.design(pd.read_pickle(k.cache/'largeA.pkl'),'X1',10)[0]
    np.testing.assert_array_equal(v.groupby('bin').X1.agg(['min','max']).values,read(W/'results/check.json')['bins'])
    return v
def exposure(mode):
    v=videos()
    if small:v=k.sample_authors(v,300,seed)
    frames=[]
    for i,l in enumerate('RS'):
        d=pd.read_pickle(k.cache/f'large{l}.pkl')
        d=d.loc[d[VIDEO_KEY].isin(v[VIDEO_KEY]),f'{VIEWER_KEY} {VIDEO_KEY} date hourmin is_click'.split()].reset_index(drop=True)
        if not small:assert len(d)==[1062742,976978][i]
        d['idx']=np.arange(len(d))
        frames.append(k.cap(d,20) if mode=='cap' else d)
    n=len(frames[0])
    d=pd.concat(frames,ignore_index=True)
    del frames
    u=pd.read_csv(k.pure/'user_features_pure.csv',usecols=f'{VIEWER_KEY} user_active_degree is_lowactive_period is_live_streamer is_video_author follow_user_num fans_user_num friend_user_num register_days'.split())
    d=d.merge(v[f'{VIDEO_KEY} {CREATOR_KEY} bin upload_type music_type first_level_category_id topics cover_len X1 X2 server_height server_width'.split()],on=VIDEO_KEY,validate='m:1').merge(u,on=VIEWER_KEY,how='left',validate='m:1')
    z,_,meta=k.encode(d,'X1')
    for l,s in zip('RS',[slice(None,n),slice(n,None)]):
        a=l+mode
        put(a+'Z',z.iloc[s].values)
        f=d.iloc[s].copy()
        f.to_pickle(C/(a+'.pkl'))
    k.save(C/(mode+'.json'),meta)
def frame(a):return pd.read_pickle(C/(a+'.pkl'))
def fit(X,y,c,bins=10,tail=False,fe=0):
    n,p=X.shape
    g=k.groups(c); G=g.max()+1
    gram=X.T@X
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-15 if tail else 1e-12)
    b=inv@(X.T@y)
    e=y-X@b
    scores=np.column_stack([np.bincount(g,weights=e*d) for d in X.T])
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    inf=scores@inv*np.sqrt(G/(G-1)*(1 if tail else (n-1)/(n-rank-fe)))
    cov=inf.T@inf
    m=X[:,bins:].mean(0)
    H=np.c_[np.eye(bins),np.tile(m,(bins,1))]
    return dict(n=n,G=G,beta=b,cov=cov,control_mean=m,mean=H@b,se=np.linalg.norm(inf@H.T,axis=0)),inf
def matrix(d,z,bins=10):
    return np.column_stack([np.eye(bins)[d.bin],z])
