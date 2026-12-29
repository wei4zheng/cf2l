import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/local.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

import sys,os,time,json,tarfile
from pathlib import Path
sys.dont_write_bytecode=True
W=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(W/'code'),str(W.parent/'kuai/code')]
import run as k
k.out=W/"results"
import psutil
np,pd=k.np,k.pd
C=W/'cache'
AG=W.parent/'measures'
A=AG/'cache/full'
smoke='--smoke' in sys.argv
O=W/('results_smoke' if smoke else 'results')
C.mkdir(exist_ok=True)
O.mkdir(exist_ok=True)
k.out=O
k.smoke=False
def read(p):return json.loads(p.read_text('utf8'))
def save(n,v):k.save(O/(n+'.json'),v)
bins=np.array(read(AG/'results/check.json')['bins'])
def pure():
    v=k.design(pd.read_pickle(k.cache/'largeA.pkl'),'X1',10)[0]
    np.testing.assert_array_equal(v.groupby('bin').X1.agg(['min','max']).values,bins)
    assert len(v)==6786
    return v
basic=f'{VIDEO_KEY} video_duration video_type upload_dt server_width server_height {CREATOR_KEY} upload_type music_type'.split()
stat=f'{VIDEO_KEY} show_cnt like_cnt valid_play_cnt play_cnt complete_play_cnt long_time_play_cnt'.split()
users=f'{VIEWER_KEY} user_active_degree is_lowactive_period is_live_streamer is_video_author follow_user_num fans_user_num friend_user_num register_days'.split()
AH=W.parent/'replication'
RO=AH/'cache'
os.environ['NUMBA_CACHE_DIR']=str(C/'numba')
os.environ['NUMBA_NUM_THREADS']='1'
def ingest():return read(RO/'manifest.json')
def table(t):
    return pd.concat([pd.read_pickle(RO/(i+'.pkl')) for n,parts in ingest().items() if n.startswith(t) for i in parts],ignore_index=True)
cols=f'{VIDEO_KEY} {VIEWER_KEY} date hourmin tab is_click long_view play_time_ms duration_ms is_like'.split()
def chunks(tag,l):
    if tag=='K':
        for n in sorted(ingest()):
            if n.startswith('log_'+('random' if l=='R' else 'standard')):
                for i in ingest()[n]:yield pd.read_pickle(RO/(i+'.pkl'))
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
def controls(v):
    z=v[['upload_type','music_type']].copy()
    ok=(v.server_height>0)&(v.server_width>0)
    z['vertical']=(v.server_height>v.server_width).astype(float).where(ok)
    z['pixels']=np.log((v.server_height*v.server_width).where(ok))
    return z
def encode(z,idx,meta):
    # Each lookup row is weighted by its pooled exposure frequency for imputation.
    weights=np.bincount(idx,minlength=len(z))
    out={}
    for col in z:
        a=z[col].reset_index(drop=True).replace([-124,'-124','-124.0','UNKNOWN',''],np.nan)
        ok=a.notna()&(weights>0)
        if not ok.any():
            meta['dropped'][col]='all_missing'
            meta['dropped'][col+'_missing']='constant'
            continue
        if a.isna().any():out[col+'_missing']=a.isna().astype('uint8')
        if col in ('upload_type','music_type','user_active_degree'):
            a=a.astype('string')
            labels=sorted(a[ok].unique())
            codes=a.map(dict(zip(labels,range(len(labels))))).astype(float)
            filled=a.fillna(labels[int(np.nanmedian(codes.values[idx]))])
            if col=='upload_type':
                f=filled[weights>0].value_counts()
                meta['rare']=list(f[f<(weights>0).sum()*.01].index)
                filled=filled.mask(filled.isin(meta['rare']),'other')
            levels=sorted(filled[weights>0].unique())
            if len(levels)==1:meta['dropped'][col]='constant'
            for t in levels[1:]:out[col+'_'+t]=(filled==t).astype('uint8')
        else:
            if a.isna().any():a=a.fillna(np.nanmedian(a.to_numpy(float)[idx]))
            out[col]=a
    for n in list(out):
        if out[n][weights>0].nunique()<2:
            meta['dropped'][n]='constant'
            del out[n]
    meta['columns'].extend(out)
    return [a.to_numpy() for a in out.values()]
class Design:
    def __init__(self,d,b,u=None,extra=False):
        self.meta=dict(columns=[],dropped={})
        v=b.loc[pd.unique(d[VIDEO_KEY])]
        vi=v.index.get_indexer(d[VIDEO_KEY]).astype('int32')
        self.v=v
        z=controls(v)
        if extra:
            for c in ['past_like','past_show','past_n','age']:z[c]=v[c]
        self.parts=[(vi,encode(z,vi,self.meta))]
        if u is not None:
            people=u.loc[pd.unique(d[VIEWER_KEY])]
            ui=people.index.get_indexer(d[VIEWER_KEY]).astype('int32')
            z=k.viewer(people.assign(date=20220408,hourmin=0))[users[1:]]
            self.parts.append((ui,encode(z,ui,self.meta)))
            days=pd.Series(pd.unique(d.date))
            weekend=pd.Series((pd.to_datetime(days,format='%Y%m%d').dt.dayofweek>=5).astype(int).values,index=days)
            ti=(d.hourmin//100+24*d.date.map(weekend)).to_numpy('int16')
            a=np.arange(48)%24*np.pi/12
            z=pd.DataFrame(dict(sin=np.sin(a),cos=np.cos(a),weekend=np.arange(48)//24))
            self.parts.append((ti,encode(z,ti,self.meta)))
        self.bin=v.bin.to_numpy(int)[vi]
        self.auth=v[CREATOR_KEY].to_numpy()[vi]
        self.x=v.X1.to_numpy()[vi]
    def z(self,i):
        return np.column_stack([a[idx[i]] for idx,part in self.parts for a in part]).astype(float,copy=False) if self.meta['columns'] else np.empty((len(self.bin[i]),0))
    def matrix(self,i,h):
        return np.column_stack([np.eye(h)[self.bin[i]],self.z(i)])
from scipy.special import stdtr
from scipy.stats import norm

def finish(peaks,gaps,errors,df,h):
    peaks=np.array(peaks)
    se=np.array(errors)
    same=peaks[...,None]==np.array([0,h-1])
    stat=np.divide(gaps,se,out=np.zeros_like(gaps),where=se>0)
    ps=np.where(same,1.,stdtr(df,-stat))
    p=np.minimum(1.,2*np.median(ps,axis=-2))
    labels=['undetermined','rise_only','fall_only','rise_then_fall']
    mde=[]
    for j,end in enumerate([0,h-1]):
        v=se[peaks!=end,j]
        mde.append((norm.ppf(.95)+norm.ppf(.8))*np.median(v) if len(v) else None)
    return dict(p_first=p[0],p_last=p[1],hit=(p<.05).all(),shape=labels[int(p[0]<.05)+2*int(p[1]<.05)],mde=mde,peaks=peaks+1,se=errors)
def shape(X,y,c,h=10):
    a=np.unique(c)
    gen=k.rng(20270401)
    peaks=[]; gaps=[]; errors=[]
    for j in range(50):
        train=np.isin(c,gen.permutation(a)[:len(a)//2])
        for m in (train,~train):
            if (X[m,:h].sum(0)==0).any():raise ValueError('empty_bin_not_estimable')
        def side(m):return k.fit(X[m],y[m],c[m],k=h)
        peak=side(train)[0].argmax()
        b,s=side(~train)
        peaks.append(peak)
        gaps.append(b[peak]-b[[0,h-1]])
        errors.append(np.linalg.norm(s[:,[peak]]-s[:,[0,h-1]],axis=0))
    return finish(peaks,gaps,errors,len(s)-1,h)

def chunks_by(c,size=50000):
    i=np.argsort(c,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(c[i]))+1,len(i)]
    start=0
    while start<len(cuts)-1:
        end=max(start+1,np.searchsorted(cuts,cuts[start]+size,side='right')-1)
        yield start,i[cuts[start]:cuts[end]],cuts[start:end]-cuts[start]
        start=end
def moments(matrix,Y,c):
    G=len(np.unique(c))
    p=matrix(slice(0,1)).shape[1]
    xx=np.empty((G,p,p))
    xy=np.empty((G,p,Y.shape[1]))
    for start,i,cut in chunks_by(c):
        X=matrix(i)
        y=Y[i]
        for j,(lo,hi) in enumerate(zip(cut,np.r_[cut[1:],len(i)]),start):
            x=X[lo:hi]
            xx[j]=x.T@x
            xy[j]=x.T@y[lo:hi]
    return xx,xy
def solve(xx,xy,h):
    gram=xx.sum(0)
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-12)
    b=inv @ xy.sum(0)
    n=int(np.trace(gram[:h,:h]))
    G=len(xx)
    H=np.c_[np.eye(h),np.tile(gram[:h,h:].sum(0)/max(1,n),(h,1))]
    scale=np.sqrt(G/(G-1)*(n-1)/(n-rank)) if G>1 and n>rank else np.nan
    return b,inv,H,scale,rank
def influence(xx,xy,b,inv,scale):
    return np.transpose(xy-xx@b,(2,0,1))@inv*scale
def halves(xx,xy,h):
    gen=k.rng(20270401)
    G=len(xx)
    store=[([],[],[]) for _ in range(xy.shape[-1])]
    bad=[]
    for step in range(1,51):
        train=np.zeros(G,bool)
        train[gen.permutation(G)[:G//2]]=True
        for m,part in [(train,'peak_selection'),(~train,'evaluation')]:
            empty=np.flatnonzero(np.diag(xx[m].sum(0))[:h]==0)+1
            if len(empty):bad.append(dict(split=step,side=part,groups=empty))
        if bad:continue
        peaks=solve(xx[train],xy[train],h)[0][:h].argmax(0)
        X,Y=xx[~train],xy[~train]
        b,inv,H,scale,rank=solve(X,Y,h)
        if not np.isfinite(scale):return [dict(shape='insufficient_df_not_estimable',split=step)]*len(store)
        inf=influence(X,Y,b,inv,scale)
        for j,(peak,(p,g,e)) in enumerate(zip(peaks,store)):
            p.append(peak)
            g.append(b[peak,j]-b[[0,h-1],j])
            s=inf[j]
            e.append(np.linalg.norm(s[:,[peak]]-s[:,[0,h-1]],axis=0))
    if bad:return [dict(shape='empty_bin_not_estimable',empty=bad)]*len(store)
    return [finish(*q,len(X)-1,h) for q in store]
