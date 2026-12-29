import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/kuai/code/run.py Prepare both KuaiRand samples and their local caches.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
LINK_KEY = 'final_video_id'
CREATOR_KEY = 'author_id'
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

import os,sys,ctypes,time,json,math
from pathlib import Path
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS OMP_THREAD_LIMIT LOKY_MAX_CPU_COUNT'.split():
    os.environ[key]='1'
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[1]
snap=root.parents[1]/'cf2l'
sys.path.insert(0,str(snap.parent))
import cf2l as cf
from cf2l.strict import strict_practice
from cf2l.core import regression
for name,m in sys.modules.copy().items():
    if name=='cf2l' or name.startswith('cf2l.'):
        if snap.is_dir():assert Path(m.__file__).resolve().parent==snap
import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits,threadpool_info
limits=threadpool_limits(1)
assert all(p['num_threads']==1 for p in threadpool_info())
seed=20270201
import pandas as pd, tarfile, hashlib
from cf2l.learners import select,residual,fold_ids
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import stdtr
from scipy.stats import norm
smoke=False
out=root/('results_smoke' if smoke else 'results')
cache=root/'cache'
data=snap.parent/'data'/'KuaiRand'
pure=data/'Pure'/'KuaiRand-Pure'/'data'
rng=np.random.default_rng
def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return list(map(clean,v))
    if isinstance(v,(np.ndarray,np.generic)):return clean(v.tolist())
    if isinstance(v,float) and not math.isfinite(v):return str(v)
    return v
def save(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(clean(v),ensure_ascii=False,indent=1,allow_nan=False),'utf8')
    tmp.replace(p)
def basic(v):
    return v[(v.video_type=='NORMAL') & (v.video_duration>=7000)].copy()
def counts(d):
    return dict(rows=len(d),videos=d[VIDEO_KEY].nunique(),authors=d[CREATOR_KEY].nunique())
def logs():
    v=basic(pd.read_csv(pure/'video_features_basic_pure.csv'))
    frames=[]
    for name in ['random','standard']:
        chunks=[]
        for p in sorted(pure.glob('log_'+name+'*')):
            for d in pd.read_csv(p,usecols=f'{VIEWER_KEY} {VIDEO_KEY} date hourmin tab is_click is_like'.split(),chunksize=100000):
                chunks.append(d.loc[d.tab==1].drop(columns='tab'))
        frames.append(pd.concat(chunks,ignore_index=True))
    v=v[v[VIDEO_KEY].isin(frames[0][VIDEO_KEY])&v[VIDEO_KEY].isin(frames[1][VIDEO_KEY])]
    stats={}
    for mode in ['eligible','X1_trim','X1_smoke']:
        if mode=='X1_trim':
            v=v[v.video_duration.between(*v.video_duration.quantile([.01,.99]))]
        if mode=='X1_smoke':
            v=sample_authors(v,300,20270401)
        stats[mode]=counts(v)
        for label,d in zip(['R','S'],frames):
            freq=d.loc[d[VIDEO_KEY].isin(v[VIDEO_KEY]),VIDEO_KEY].value_counts()
            stats[mode][label]=int(freq.sum())
            stats[mode][label+'50']=int(freq.clip(upper=50).sum())
            if label=='S':stats[mode]['S20']=int(freq.clip(upper=20).sum())
    save(out/'pure_inventory.json',stats)
    print(stats,flush=True)
    return frames
def sample_authors(v,n,s):
    a=np.sort(v[CREATOR_KEY].unique())
    return v[v[CREATOR_KEY].isin(rng(s).choice(a,min(n,len(a)),replace=False))].copy()

def groups(c):
    return np.unique(c,return_inverse=True)[1].ravel()
def fit(D,y,c,w=None,k=10):
    # First k columns are the complete bin basis, or its residuals.
    w=np.ones(len(y)) if w is None else w
    if len(D)>200000:
        gram=np.zeros((D.shape[1],D.shape[1]))
        for start in range(0,len(D),32768):
            s=slice(start,start+32768)
            gram+=D[s].T@(w[s,None]*D[s])
    else:gram=D.T@(w[:,None]*D)
    inv=np.linalg.pinv(gram,hermitian=True,rcond=1e-12)
    b=inv@(D.T@(w*y))
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    g=groups(c)
    G=g.max()+1
    e=w*(y-D@b)
    scores=np.column_stack([np.bincount(g,weights=e*d) for d in D.T])
    influence=scores@inv[:,:k]
    influence*=np.sqrt(G/(G-1)*(len(y)-1)/(len(y)-rank))
    return b[:k],influence
def contrast(b,s):
    i=int(np.argmax(b))
    diff=b[i]-b[-1]
    se=np.linalg.norm(s[:,i]-s[:,-1])
    return dict(peak=i+1,gap=diff,se=se,p=stdtr(len(s)-1,-diff/se) if se else 1.)
def aggregate(peak,gap,se,df):
    same=peak[...,None]==np.array([0,9])
    stat=np.divide(gap,se,out=np.zeros_like(gap),where=se>0)
    ps=np.where(same,1.,stdtr(df,-stat))
    p=np.minimum(1.,2*np.median(ps,axis=-2))
    return p,(p<.05).all(axis=-1)
def shape(D,y,c,w=None,reps=50):
    a=np.unique(c)
    gen=rng(20270401)
    peaks=[]; gaps=[]; errors=[]
    for j in range(reps):
        train=np.isin(c,gen.permutation(a)[:len(a)//2])
        if any((D[m,:10].sum(0)==0).any() for m in (train,~train)):
            raise ValueError('empty_bin after splitting creators')
        def side(m):
            return fit(D[m],y[m],c[m],None if w is None else w[m])
        h=side(train)[0].argmax()
        b,s=side(~train)
        peaks.append(h)
        gaps.append(b[h]-b[[0,9]])
        errors.append(np.linalg.norm(s[:,[h]]-s[:,[0,9]],axis=0))
    peaks=np.array(peaks)
    p,hit=aggregate(peaks,np.array(gaps),np.array(errors),len(s)-1)
    labels=['undetermined','rise_only','fall_only','rise_then_fall']
    mde=[]
    for j,h in enumerate([0,9]):
        v=np.array(errors)[peaks!=h,j]
        mde.append((norm.ppf(.95)+norm.ppf(.8))*np.median(v) if len(v) else None)
    return dict(p_first=p[0],p_last=p[1],hit=hit,shape=labels[int(p[0]<.05)+2*int(p[1]<.05)],mde=mde,peaks=peaks+1,se=errors)
def folds(c):
    f=fold_ids(c,5,rng(seed))
    assert pd.DataFrame(dict(c=c,f=f)).groupby('c').f.nunique().max()==1
    return f
def history(v):
    v=v.sort_values([CREATOR_KEY,'upload_dt',VIDEO_KEY])
    g=v.groupby(CREATOR_KEY)
    early=g.cumcount()<g[VIDEO_KEY].transform('size')//2
    train=v[early].copy()
    train['past_like']=np.log1p(train.like_cnt)
    train['past_show']=np.log1p(train.show_cnt)
    h=train.groupby(CREATOR_KEY).agg(past_like=('past_like','mean'),past_show=('past_show','mean'),past_n=(VIDEO_KEY,'size'))
    return v[~early].join(h,on=CREATOR_KEY)
import psutil
from scipy.linalg import qr
sys.path.insert(0,str(root/'code'))
import fast
def wait_memory(step=None):
    step=step or active_step
    if step=='ref' and ref_running:return
    path=cache/('T_'+step+'.json')
    # Bootstrap only before the first measurement for the step.
    peak=json.loads(path.read_text('utf8'))['peak_bytes'] if path.exists() else (2_000_000_000 if step=='ref' else 1_000_000_000)
    required=peak+1_000_000_000
    start=time.monotonic()
    next_log=0
    while True:
        missing=required-psutil.virtual_memory().available
        if missing<=0:return
        elapsed=time.monotonic()-start
        if elapsed>=next_log or elapsed>=3600:
            msg=f'{time.ctime()} pid={os.getpid()} {step} waited={elapsed:.0f}s required={required} missing={missing} bytes'
            with (out/'memory.log').open('a',encoding='utf8') as log:print(msg,file=log)
            print(msg,flush=True)
            next_log+=600
            if elapsed>=3600:raise TimeoutError(msg)
        time.sleep(min(10,3600-elapsed))

active_step='smoke' if smoke else 'prepare'
ref_running=False

def item(key,fn):
    path=out/(key+'.json')
    if not path.exists():
        if not key.startswith('test_'):
            wait_memory('ml' if not smoke and key.endswith('_ml_curve') else None)
        start=time.perf_counter()
        cpu=time.process_time()
        value=fn()
        save(path,dict(key=key,seconds=time.perf_counter()-start,cpu=time.process_time()-cpu,value=value))
        print(key,round(time.perf_counter()-start,3),flush=True)
    return json.loads(path.read_text('utf8'))['value']
spec={
 'KuaiRand-1K.tar.gz':(1.08,'6b0b9c8222d67fcd4c676218edca3f1f'),
 'kuairand_video_captions.csv':(3.1,'9fd4e7587ffd0c8dc289d013858fb229'),
 'kuairand_video_categories.csv':(3.5,'8a4c772d3d8f8cf65fa1e1eb896f4177')}
archive=data/next(iter(spec))
def stream(member,cols=None,header=False):
    with tarfile.open(archive,mode='r|gz',bufsize=1024**2) as tar:
        for m in tar:
            if m.isfile() and Path(m.name).name=='video_features_'+member+'_1k.csv':
                with tar.extractfile(m) as f:
                    if header:
                        yield f.readline().decode('utf-8-sig').strip().split(',')
                    else:
                        # Give pandas a read-only stream without seeking on the tar pipe.
                        class Reader:
                            def read(self,n=-1):return f.read(n)
                        yield from pd.read_csv(Reader(),usecols=cols,chunksize=75000)
                return
    raise ValueError(member)
def audit():
    checks={}
    for name,(size,md5) in spec.items():
        p=data/name
        n=p.stat().st_size if p.exists() else 0
        rec=checks[name]=dict(bytes=n,expected=md5,ok=False)
        if n>=size*.87*1024**3:
            h=hashlib.md5()
            with p.open('rb') as f:
                for block in iter(lambda:f.read(4194304),b''):h.update(block)
            rec.update(md5=h.hexdigest(),ok=h.hexdigest()==md5 and p.stat().st_size==n)
            if rec['ok']:
                if p==archive:
                    save(out/'audit.json',checks)
                    rec['headers']={}
                    with tarfile.open(p,'r|gz',bufsize=1024**2) as tar:
                        for m in tar:
                            for kind in ('basic','statistic'):
                                if m.isfile() and Path(m.name).name=='video_features_'+kind+'_1k.csv':
                                    with tar.extractfile(m) as f:
                                        rec['headers'][kind]=f.readline().decode('utf-8-sig').strip().split(',')
                            if len(rec['headers'])==2:break
                    if len(rec['headers'])!=2:raise ValueError('1K missing table')
                else:rec['headers']=list(pd.read_csv(p,nrows=0))
        save(out/'audit.json',checks)
        print(name,n,rec['ok'],flush=True)
    return checks


def prepare_one(headers):
    cols=f'{VIDEO_KEY} {CREATOR_KEY} video_type video_duration server_width server_height upload_type music_type upload_dt'.split()
    stat=f'{VIDEO_KEY} like_cnt show_cnt valid_play_cnt'.split()
    freq=pd.Series(dtype='int64')
    for d in stream('basic',[VIDEO_KEY,CREATOR_KEY,'video_type','video_duration']):
        freq=freq.add(basic(d)[CREATOR_KEY].value_counts(),fill_value=0)
    pool=np.sort(freq[freq>=40].index.to_numpy())
    def draw(n):
        return rng(20270402).choice(pool,min(len(pool),n),replace=False)
    sizes=[200,2000] if smoke else [2000]
    ids=np.unique(np.concatenate([draw(n) for n in sizes]))
    print('eligible authors',len(pool),flush=True)
    v=pd.concat([basic(d[d[CREATOR_KEY].isin(ids)]) for d in stream('basic',cols)],ignore_index=True)
    keep=pd.Index(v[VIDEO_KEY])
    s=pd.concat([d[d[VIDEO_KEY].isin(keep)] for d in stream('statistic',stat)])
    v=v.merge(s,how='left',validate='1:1')
    v['upload_dt']=pd.to_datetime(v.upload_dt.astype(str),errors='coerce')
    for col in stat[1:]:
        v[col]=pd.to_numeric(v[col],errors='coerce').where(lambda a:a>=0)
    save(out/'B_format.json',dict(pool=len(pool),missing=v.isna().sum().to_dict()))
    v=history(v)
    days=(pd.Timestamp('2022-05-08')-v.upload_dt).dt.days
    v['age']=np.log1p(days.where(days>=0))
    v['Ya']=np.log1p(v.like_cnt)
    v['Yb']=v.valid_play_cnt/v.show_cnt.where(v.show_cnt>=20)
    v['exposure']=np.log1p(v.show_cnt)
    samples={n:cap(v[v[CREATOR_KEY].isin(draw(n))],30,CREATOR_KEY,20270402) for n in sizes}
    return samples

def build_b(checks):
    samples=prepare_one(checks[archive.name]['headers'])
    union=pd.concat(samples.values()).drop_duplicates(VIDEO_KEY)
    union=supplemental(union,'B_union',checks).set_index(VIDEO_KEY,drop=False)
    for n,sample in samples.items():
        v=union.loc[sample[VIDEO_KEY]].reset_index(drop=True)
        label='B' if n==min(samples) else 'benchB'
        info=dict(total=len(v),matched=v.comparable.sum(),equal=v.equal.sum(),ratio=v.equal.mean())
        save(out/(label+'_duration.json'),info)
        print(label,info,flush=True)
        if info['ratio']<.95:raise ValueError('duration < 95%')
        p=cache/('s2_'+str(n)+'.pkl')
        v.to_pickle(p.with_suffix('.tmp'))
        p.with_suffix('.tmp').replace(p)
def cap(d,n,key=VIDEO_KEY,s=20270401):
    return d.sample(frac=1,random_state=s).groupby(key,sort=False).head(n).reset_index(drop=True)
def supplemental(v,part,checks):
    for filename in list(spec)[1:]:
        caption='captions' in filename
        header=checks[filename]['headers']
        fields=[LINK_KEY]
        if caption:
            fields+=['duration','caption']
            cover=next((x for x in ['show_cover_text'] if x in header),None)
            if cover is None:raise ValueError('check cover column '+str(header))
            fields.append(cover)
        else:fields.append('first_level_category_id')
        ids=pd.Index(v[VIDEO_KEY])
        parts=[]
        remaining=len(ids)
        with pd.read_csv(data/filename,chunksize=50000,usecols=fields,keep_default_na=False) as chunks:
            for d in chunks:
                parts.append(d.loc[d[LINK_KEY].isin(ids)].copy())
                remaining-=len(parts[-1])
                if remaining==0:break
        add=pd.concat(parts,ignore_index=True).rename(columns={LINK_KEY:VIDEO_KEY})
        v=v.merge(add,how='left',validate='1:1')
        if caption:
            duration=pd.to_numeric(v.duration,errors='coerce')
            v['comparable']=duration.notna()
            v['equal']=duration.eq(v.video_duration)
            ratio=v.equal.mean()
            save(out/(part+'_duration.json'),dict(total=len(v),matched=duration.notna().sum(),equal=duration.eq(v.video_duration).sum(),ratio=ratio))
            if not ratio>=.95:raise ValueError(f'{part} duration agreement {ratio} below 95%')
            text=v.caption.astype('string')
            v['X2']=text.str.replace(r'[#@][^\s#@]*','',regex=True).str.strip().str.len().astype(float)
            v['topics']=text.str.count(r'#[^\s#@]+').astype(float)
            v['cover_len']=v[cover].astype('string').str.len().astype(float)
            v=v.drop(columns=['caption',cover,'duration'])
    v['X1']=v.video_duration/1000
    return v
def viewer(d):
    date=pd.to_datetime(d.date,format='%Y%m%d')
    a=d.hourmin.floordiv(100)*np.pi/12
    u=d[['user_active_degree','is_lowactive_period','is_live_streamer','is_video_author']].copy()
    for name in ['follow_user_num','fans_user_num','friend_user_num','register_days']:
        u[name]=np.log1p(d[name].where(d[name]>=0))
    return u.assign(sin=np.sin(a),cos=np.cos(a),weekend=(date.dt.dayofweek>=5).astype(float))
def encode(d,x,exposure=False,reference_rows=None):
    unique=~d[VIDEO_KEY].duplicated()
    z=d[['upload_type','music_type','first_level_category_id','topics','cover_len','X2' if x=='X1' else 'X1']].copy()
    valid=(d.server_height>0)&(d.server_width>0)
    z['vertical']=(d.server_height>d.server_width).astype(float).where(valid)
    z['pixels']=np.log((d.server_height*d.server_width).where(valid))
    cats=['upload_type','music_type','first_level_category_id']
    people=[]
    if VIEWER_KEY in d:
        u=viewer(d)
        people=list(u)
        z=z.join(u)
        cats.append('user_active_degree')
    else:
        for col in ['past_like','past_show','past_n','age']+(['exposure'] if exposure else []):z[col]=d[col]
    if people:del u
    base={}; vs=[]; rare={}; level='first_level_category_id'
    for col in z:
        a=z.pop(col).replace([-124,'-124','-124.0','UNKNOWN',''],np.nan)
        if a.isna().any():
            base[col+'_missing']=a.isna().astype(float)
            if col in people:vs.append(col+'_missing')
        if col in cats:
            a=a.astype('string')
            labels=sorted(a.dropna().unique())
            codes=a.map(dict(zip(labels,range(len(labels))))).astype(float)
            if not labels:raise ValueError('all missing '+col)
            filled=a.fillna(labels[int(codes.median())])
            freq=filled[unique].value_counts() if col not in people else filled.value_counts()
            if col=='upload_type':
                rare[col]=list(freq[freq<unique.sum()*.01].index)
                filled=filled.mask(filled.isin(rare[col]),'other')
            if col==level:
                cat=filled
                order=list(freq.index)
                continue
            for k,b in pd.get_dummies(filled,prefix=col,drop_first=True,dtype=np.uint8).items():
                base[k]=b
                if col in people:vs.append(k)
        else:
            base[col]=a.fillna(a.median())
            if col in people:vs.append(col)
    for n in range(min(20,len(order)),-1,-1):
        one=pd.get_dummies(cat.where(cat.isin(order[:n]),'other'),prefix=level,drop_first=True,dtype=np.uint8)
        if len(base)+one.shape[1]<=60:break
    if reference_rows is not None:
        # R precedes S. Fit all encodings on the pooled rows, retain only
        # viewer features for the propensity model and the R design for OLS.
        base.update(one.items())
        V=np.column_stack([base[k].to_numpy(float) for k in vs])
        D=np.empty((reference_rows,10+len(base)))
        D[:,:10]=0
        D[np.arange(reference_rows),d.bin.to_numpy()[:reference_rows]]=1
        columns=list(base)
        for i,k in enumerate(columns,10):
            D[:,i]=base.pop(k).to_numpy()[:reference_rows]
        if len(columns)>60 or not np.isfinite(D).all() or not np.isfinite(V).all():
            raise ValueError('invalid controls')
        return D,V,dict(columns=columns,merged=len(order)-n,extra_merged=min(20,len(order))-n,rare=rare)
    Z=pd.DataFrame(base).join(one).astype(float)
    if Z.shape[1]>60 or not np.isfinite(Z.values).all():raise ValueError('invalid controls')
    return Z,vs,dict(columns=list(Z),merged=len(order)-n,extra_merged=min(20,len(order))-n,rare=rare)


def weights(d,V,kind):
    y=d.S.to_numpy(int)
    f=folds(d[VIEWER_KEY].to_numpy())
    p=np.empty(len(y))
    for j in range(5):
        m=f==j
        model=(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)) if kind=='logit'
               else HistGradientBoostingClassifier(random_state=seed))
        p[m]=model.fit(V[~m],y[~m]).predict_proba(V[m])[:,1]
    p=p[y==0]
    w=p/(1-p)
    w=np.clip(w,*np.quantile(w,[.01,.99]))
    if not np.isfinite(w).all():raise ValueError('nonfinite weights')
    return w/w.mean()
def selection_rows(c,limit=30000):
    if len(c)<=limit:return np.arange(len(c))
    authors,n=np.unique(c,return_counts=True)
    order=rng(seed).permutation(len(n))
    chosen=order[n[order].cumsum()<=limit]
    if len(chosen)<5:raise ValueError('fewer than five authors')
    return np.flatnonzero(np.isin(c,authors[chosen]))

def nuisance(Z,c,a,limit=30000):
    ix=selection_rows(c,limit)
    name,_=select(Z[ix],a[ix],c[ix],folds(c[ix]),rng(seed))
    return residual(Z,a,folds(c),name),name

def bin_residuals(B,Z,c,token=None):
    if token:
        digest=hashlib.sha256()
        for arr in (B,Z,c):digest.update(np.ascontiguousarray(arr))
        path=cache/(token+'_'+digest.hexdigest()+'.npz')
        if path.exists():
            with np.load(path) as data:return data['D'],data['names'].tolist()
    cols,names=[],[]
    for j,a in enumerate(B.T):
        wait_memory('smoke' if smoke else 'ml')
        r,name=nuisance(Z,c,a)
        cols.append(r);names.append(name)
        print('bin',token,j+1,flush=True)
    D=np.column_stack(cols)
    if token:
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.savez(f,D=D,names=names)
        tmp.replace(path)
    return D,names

def curve(B,y,Z,c,how,w=None,shared=None):
    if how=='ml':
        D,names=shared if shared is not None else bin_residuals(B,Z,c)
        yr,name=nuisance(Z,c,y)
        names=names+[name]
        b,s=fit(D,yr,c,k=B.shape[1])
    else:
        b,s=fit(B if how=='raw' else np.c_[B,Z],y,c,w,B.shape[1])
        names=[]
    return dict(centered=b-b.mean(),scores=s-s.mean(1,keepdims=True),authors=np.unique(c),learners=names,**contrast(b,s))
def distance(curves):
    a=np.unique(np.concatenate([v['authors'] for v in curves.values()]))
    gen=rng(seed)
    draws={}; est={}
    for name,v in curves.items():
        scores=np.zeros((len(a),10))
        scores[np.searchsorted(a,v['authors'])]=v['scores']
        est[name]=np.array(v['centered'])
        draws[name]=[scores]
    for j in range(10):
        W=gen.multinomial(len(a),np.full(len(a),1/len(a)),size=50)-1
        for name,v in draws.items():v.append(est[name]+W@v[0])
    draws={k:np.vstack(v[1:]) for k,v in draws.items()}
    def rms(x):return np.sqrt(np.mean(x*x,axis=-1))
    def ci(x):return np.quantile(x,[.025,.975])
    result={}
    for ref in ['R','logit','tree']:
        d={}; boot={}
        for name in ['raw','linear','ml']:
            d[name]=rms(est[name]-est[ref])
            boot[name]=rms(draws[name]-draws[ref])
        delta=ci(boot['linear']-boot['ml'])
        ok=d['linear']>0 and d['ml']<=.8*d['linear'] and delta[0]>0
        result[ref]=dict(rms=d,intervals={k:ci(v) for k,v in boot.items()},difference=d['linear']-d['ml'],ci=delta,K1=ok)
    if not smoke:result['report']='ML closer' if result['logit']['K1'] else 'no difference'
    return result
def plot(key,curves):
    colors=['#144b70','#148764','#873878','#d67523','#ba2844','#404040']
    vals=np.array([v['centered'] for v in curves.values()])
    scale=max(abs(vals.ravel()).max(),1e-10)
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="420">',
           '<rect width="840" height="420" fill="white"/>',f'<text x="16" y="22">{key}  {"SMOKE" if smoke else ""}</text>',
           '<path d="M70 210H810" stroke="#999"/>']
    for j,(name,v) in enumerate(curves.items()):
        points=' '.join(f'{80+710*i/(len(vals[j])-1)},{210-150*b/scale}' for i,b in enumerate(vals[j]))
        parts+= [f'<polyline points="{points}" stroke="{colors[j]}" fill="none" stroke-width="2"/>',
                 f'<text x="{90+j*110}" y="405" fill="{colors[j]}">{name}</text>']
    for i in range(vals.shape[1]):parts.append(f'<text x="{75+710*i/(vals.shape[1]-1)}" y="380">{i+1}</text>')
    for j in [-1,0,1]:parts.append(f'<text x="3" font-size="12" y="{210-j*150}">{scale*j:.3g}</text>')
    (out/(key+'.svg')).write_text('\n'.join(parts+['</svg>']),'utf8')
def controls(z,columns):
    idx=np.flatnonzero(np.ptp(z,axis=0)>0)
    W=z[:,idx]
    W=(W-W.mean(0))/W.std(0)
    _,R,p=qr(W,mode='economic',pivoting=True)
    rank=np.sum(abs(R.diagonal())>max(W.shape)*np.finfo(float).eps*abs(R[0,0])) if W.size else 0
    keep=np.sort(p[:rank])
    dropped=np.setdiff1d(np.arange(z.shape[1]),idx[keep])
    return W[:,keep],[columns[i] for i in dropped]

def methods(key,y,x,Z,c,cv,peak,traditional,probe=None):
    args=(y,x,Z,c)
    W,dropped=traditional
    adjusted=(y,x,W,c)
    df=len(np.unique(c))-1
    def run(fn):
        if fn in ['cv','linear']:return cf.inverted_u_test(*args,learner=fn,seed=seed)
        if fn=='peak':return cf.peak_set(*args,knots=3,seed=seed)
        if fn=='strict':
            r=strict_practice(*adjusted)
            r['dropped_controls']=dropped
            r.update(practice1=r['a'] and r['b1'] and r['c'] and r['d'],practice2=r['a'] and r['b2'] and r['c'])
            return r
        r=getattr(cf,fn)(*adjusted)
        r['dropped_controls']=dropped
        if fn=='quadratic':
            a,b=np.array(r['beta'][:2])/r['se'][:2]
            r['p_square']=2*t.sf(abs(b),df)
            r['p']=min(1.,2*t.sf(min(a,-b),df))
        else:
            a,b=r['t']
            r['p']=min(1.,(2 if fn=='two_lines' else 1)*t.sf(min(a,-b),df))
        return r
    if probe:return run(probe)
    names=['quadratic','lind_mehlum','strict','two_lines','linear']
    if cv:names.append('cv')
    if peak:names.append('peak')
    return {n:item(key+'_'+n,lambda:run(n)) for n in names}
def design(v,x,k):
    v=v.dropna(subset=[x])
    lo,hi=v[x].quantile([.01,.99])
    v=v[v[x].between(lo,hi)].sort_values([x,VIDEO_KEY]).copy()
    assert (v[x]>0).all() if x=='X1' else (v[x]>=0).all()
    v['bin']=np.arange(len(v))*k//len(v)
    return v, [lo,hi]


def dataset(part,x,y,variant,bench=False):
    one=part=='B'
    small=smoke and not bench
    # Pure pickles precede trimming and the 300-author smoke draw.
    base=cache/('small' if smoke else 'large')
    v=pd.read_pickle(cache/('s2_200.pkl' if small else 's2_2000.pkl') if one else str(base)+'A.pkl')
    if one:v=v.dropna(subset=[y])
    v,limits_x=design(v,x,10)
    if not one:
        if small:v=sample_authors(v,300,20270401)
        frames=[]
        for a in ['R','S']:
            d=pd.read_pickle(str(base)+a+'.pkl')
            if variant=='all':
                d=d.loc[d[VIDEO_KEY].isin(v[VIDEO_KEY]),[VIEWER_KEY,VIDEO_KEY,'date','hourmin',y]]
            else:d=d[d[VIDEO_KEY].isin(v[VIDEO_KEY])]
            if variant!='all':d=cap(d,50 if a=='S' and variant=='cap50' else 20)
            d['S']=int(a=='S')
            frames.append(d)
        nr=len(frames[0])
        d=pd.concat(frames,ignore_index=True)
        del frames
        if variant=='all':
            v=v[f'{VIDEO_KEY} {CREATOR_KEY} bin upload_type music_type first_level_category_id topics cover_len X1 X2 server_height server_width'.split()]
        d=d.merge(v,on=VIDEO_KEY,validate='m:1')
        u=pd.read_csv(pure/'user_features_pure.csv',usecols=f'{VIEWER_KEY} user_active_degree is_lowactive_period is_live_streamer is_video_author follow_user_num fans_user_num friend_user_num register_days'.split())
        d=d.merge(u,on=VIEWER_KEY,how='left',validate='m:1')
        del u
        if variant=='all':
            assert d.S.iloc[:nr].eq(0).all() and d.S.iloc[nr:].eq(1).all()
            D,V,meta=encode(d,x,reference_rows=nr)
            meta.update(n=counts(d),controls=D.shape[1]-10,trim=limits_x,zero=int(v[x].eq(0).sum()),R=counts(d.iloc[:nr]),S=counts(d.iloc[nr:]))
            return d[['S',VIEWER_KEY]].copy(),D,V,meta,d[y].to_numpy(float)[:nr].copy(),d[CREATOR_KEY].to_numpy()[:nr].copy()
    else:d=v.reset_index(drop=True)
    Z,view,meta=encode(d,x,variant=='show')
    meta.update(n=counts(d),controls=Z.shape[1],trim=limits_x,zero=int(v[x].eq(0).sum()))
    if not one:meta.update(R=counts(d[d.S==0]),S=counts(d[d.S==1]))
    return d,Z,view,meta

def ref_curve(D,Y,C,w):
    b,s=fit(D,Y,C,w)
    return dict(centered=b-b.mean(),scores=s-s.mean(1,keepdims=True),authors=np.unique(C),
                learners=[],ess=len(Y) if w is None else w.sum()**2/(w@w),**contrast(b,s))

def references(x,y,key):
    global active_step,ref_running
    refs=['R','logit','tree']
    def path(ref,kind):return out/f'{key}_{ref}_{kind}.json'
    if all(path(ref,k).exists() for ref in refs for k in ('curve','shape')):
        return {ref:json.loads(path(ref,'curve').read_text('utf8'))['value'] for ref in refs}
    active_step='smoke' if smoke else 'ref'
    fast.cache.clear()
    wait_memory()
    ref_running=True
    try:return compute_references(x,y,key,refs)
    finally:ref_running=False

def compute_references(x,y,key,refs):
    d,D,V,meta,Y,C=dataset('A',x,y,'all')
    save(out/(key+'_all_sample.json'),meta)
    curves={}
    pending={}
    for ref in refs:
        prefix=key+'_'+ref
        w=None
        if ref!='R' and not all((out/(prefix+s+'.json')).exists() for s in ['_curve','_shape']):
            wait_memory()
            wpath=cache/(('small_' if smoke else 'large_')+x+'_'+ref+'.npy')
            if not wpath.exists():
                started=time.perf_counter()
                w=weights(d,V,ref)
                with wpath.with_suffix('.tmp').open('wb') as f:np.save(f,w)
                wpath.with_suffix('.tmp').replace(wpath)
                save(out/(prefix+'_weight.json'),dict(seconds=time.perf_counter()-started,value=dict(n=len(w))))
            else:w=np.load(wpath)
            assert len(w)==len(Y)
        pending[prefix]=w
    del d,V
    for ref in refs:
        prefix=key+'_'+ref
        w=pending[prefix]
        curves[ref]=item(prefix+'_curve',lambda:ref_curve(D,Y,C,w))
        item(prefix+'_shape',lambda:shape(D,Y,C,w))
    return curves

def use_cv(source,variant,primary,scale):
    if variant=='cap50':return False
    if source=='R' or variant=='show':return primary and scale=='raw'
    return scale=='raw' or primary

def task(job):
    global active_step
    part,x,y,variant=job
    key='_'.join(job)
    one=part=='B'
    primary=x=='X1' and y in ('is_click','Ya')
    curves=references(x,y,key) if not one and variant=='base' else {}
    active_step='smoke' if smoke else part
    wait_memory()
    d,Z,view,meta=dataset(*job)
    save(out/(key+'_sample.json'),meta)
    X=d[x].to_numpy(float)
    Y=d[y].to_numpy(float)
    C=d[CREATOR_KEY].to_numpy()
    B=np.eye(10)[d.bin]
    z=Z.to_numpy(float)
    use=np.ones(len(X),bool) if one else d.S.to_numpy()==1
    if variant!='cap50':
        for name in (['linear','ml'] if one else ['raw','linear','ml']):
            def compute():
                shared=None
                if name=='ml':
                    shared=bin_residuals(B[use],z[use],C[use],part+'_'+x+'_'+variant)
                return curve(B[use],Y[use],z[use],C[use],name,shared=shared)
            curves[name]=item(key+'_'+name+'_curve',compute)

        if not one:item(key+'_K1',lambda:distance(curves))
    for source,sub in ([('video',use)] if one else [('S',use)]+([('R',~use)] if variant=='base' else [])):
        traditional=controls(z[sub],meta['columns'])
        for scale in ['raw']:
            tag=key+'_'+source+'_'+scale
            xx=X[sub]
            if scale=='ln':xx=np.log(xx) if x=='X1' else np.log1p(xx)
            cv=use_cv(source,variant,primary,scale)
            peak=one and primary and variant=='base' and scale=='raw'
            r=methods(tag,Y[sub],xx,z[sub],C[sub],cv,peak,traditional)
            flags={k:v.get('verdict',v.get('hit',v.get('interior'))) for k,v in r.items() if k!='strict'}
            flags.update({k:r['strict'][k] for k in ['a','b1','b2','c','d','practice1','practice2']})
            if one and cv:
                flags['K3']='disagreement' if r['cv']['hit'] and curves['ml']['p']>=.05 else r['cv']['verdict']
                if smoke:flags.pop('K3')
            elif source=='S':
                for ref in ['R','logit','tree']:
                    path=out/('_'.join([part,x,y,'base',ref,'shape'])+'.json')
                    flags[ref+'_shape']=json.loads(path.read_text('utf8'))['value']['shape']
            save(out/(tag+'_flags.json'),flags)
def verified():
    checks=json.loads((cache/'verified.json').read_text('utf-8-sig'))
    for name,(_,digest) in spec.items():
        st=(data/name).stat()
        r=checks[name]
        assert r['ok'] and r['md5']==digest and r['bytes']==st.st_size and r['mtime']==int(st.st_mtime)
    return checks

def prepare():
    checks=verified() if smoke and 'verified' in sys.argv else audit()
    save(out/'audit.json',checks)
    if not all(checks[n]['ok'] for n in spec):raise ValueError('invalid file')
    marker=out/'prepared.json'
    ready=(not smoke and marker.exists() and json.loads(marker.read_text('utf8'))==checks
           and all((cache/p).exists() for p in ['largeA.pkl','largeR.pkl','largeS.pkl','s2_2000.pkl'])
           and all((out/(part+'_duration.json')).exists() for part in 'AB'))
    if not ready and not (smoke and 'verified' in sys.argv):
        wait_memory()
        frames=logs()
        v=basic(pd.read_csv(pure/'video_features_basic_pure.csv'))
        for name,d in zip(['R','S'],frames):
            v=v[v[VIDEO_KEY].isin(d[VIDEO_KEY])]
            d.to_pickle(cache/(('small' if smoke else 'large')+name+'.pkl'))
        del frames,d
        v=supplemental(v,'A',checks)
        v.to_pickle(cache/(('small' if smoke else 'large')+'A.pkl'))
    if not ready and (not smoke or not (cache/'s2_200.pkl').exists() or not (cache/'s2_2000.pkl').exists()):
        wait_memory()
        build_b(checks)
    for part,p in [('A','smallA.pkl' if smoke else 'largeA.pkl'),('B','s2_200.pkl' if smoke else 's2_2000.pkl')]:
        assert json.loads((out/(part+'_duration.json')).read_text('utf8'))['ratio']>=.95
        v=pd.read_pickle(cache/p)
        lo,hi=v.X2.quantile([.01,.99])
        save(out/(part+'_log_check.json'),dict(q01=lo,q99=hi,zeros=(v.X2.between(lo,hi)&v.X2.eq(0)).sum(),missing=v.X2.isna().sum()))
    if not smoke:
        save(marker,checks)
        if not ready:save(cache/'T_prepare.json',dict(peak_bytes=psutil.Process().memory_info().rss))
    save(out/'status.json',dict(smoke=smoke,ready=['A','B'],completed=False))


if __name__=='__main__':
    cache.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    prepare()
