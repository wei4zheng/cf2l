import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python run.py    Load monthly analysis utilities for main.py.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import os,sys,json,math,tarfile
from pathlib import Path
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='1'
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
limits=threadpool_limits(1)
root=Path(__file__).resolve().parents[1]
data=root.parents[1]/'data/KuaiRand'
pure=data/'Pure/KuaiRand-Pure/data'
archive=data/'KuaiRand-1K.tar.gz'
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
def groups(c):
    return np.unique(c,return_inverse=True)[1].ravel()
def history(v):
    v=v.sort_values(['author_id','upload_dt','video_id'])
    g=v.groupby('author_id')
    early=g.cumcount()<g.video_id.transform('size')//2
    train=v[early].copy()
    train['past_like']=np.log1p(train.like_cnt)
    train['past_show']=np.log1p(train.show_cnt)
    h=train.groupby('author_id').agg(past_like=('past_like','mean'),past_show=('past_show','mean'),past_n=('video_id','size'))
    return v[~early].join(h,on='author_id')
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
def cap(d,n,key='video_id',s=20270401):
    return d.sample(frac=1,random_state=s).groupby(key,sort=False).head(n).reset_index(drop=True)
def encode(d,x,exposure=False,reference_rows=None):
    unique=~d.video_id.duplicated()
    z=d[['upload_type','music_type','first_level_category_id','topics','cover_len','X2' if x=='X1' else 'X1']].copy()
    valid=(d.server_height>0)&(d.server_width>0)
    z['vertical']=(d.server_height>d.server_width).astype(float).where(valid)
    z['pixels']=np.log((d.server_height*d.server_width).where(valid))
    cats=['upload_type','music_type','first_level_category_id']
    people=[]
    if 'user_id' in d:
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
def design(v,x,k):
    v=v.dropna(subset=[x])
    lo,hi=v[x].quantile([.01,.99])
    v=v[v[x].between(lo,hi)].sort_values([x,'video_id']).copy()
    assert (v[x]>0).all() if x=='X1' else (v[x]>=0).all()
    v['bin']=np.arange(len(v))*k//len(v)
    return v, [lo,hi]
