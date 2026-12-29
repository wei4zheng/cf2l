"""Prepare the seven consumption topics and fit exposure models."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'analysis.py':
    print('Prepare the seven consumption topics and fit exposure models.\nHelper module. See the analysis commands for the entry point.')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from gate import *
from scipy.linalg import qr
cats='food beauty fashion cars travel home_and_real_estate digital_technology'.split()
smoke='--smoke' in sys.argv
O=W/('results_smoke' if smoke else 'results')
checkdata=json.loads((C/'check.json').read_text('utf8'))
assert abs(checkdata['P2']-8.9746)<.01
if not smoke:assert (W/'results_smoke/results.json').is_file()
T=[]
def table(title,rows):
    if isinstance(rows,dict):rows=[rows]
    assert rows
    T.append(dict(title=title,rows=rows))
def features(b):
    b['topic']=b.first_level_category_name.replace({'\u7f8e\u98df': 'food', '\u7f8e\u5986': 'beauty', '\u65f6\u5c1a': 'fashion', '\u6c7d\u8f66': 'cars', '\u65c5\u6e38': 'travel', '\u623f\u4ea7\u5bb6\u5c45': 'home_and_real_estate', '\u9ad8\u65b0\u6570\u7801': 'digital_technology'}).fillna('missing')
    b['C1']=b.topic.isin(cats).astype(int)
    b['vertical']=(b.server_height>b.server_width).astype(int)
    b['five']=b.bin//2
    b['AD']=b.video_type.eq('AD').astype(int)
    b['three']=-1
    ad=b[b.AD==1].sort_index().sort_values('video_duration',kind='stable')
    b.loc[ad.index,'three']=np.arange(len(ad))*3//len(ad)+1
    return b
def logs(b):
    frames=[]
    for s,t in enumerate(['random','standard']):
        for x in pd.read_csv(P/f'log_{t}_4_22_to_5_08_pure.csv',usecols='video_id user_id date hourmin tab comment_stay_time'.split()+Y[:5],chunksize=200000):
            x=x[x.tab.eq(1)&x.video_id.isin(b.index)&x.date.between(20220422,20220508)].copy()
            x['S']=s
            x['Y6']=x.pop('comment_stay_time')>0
            frames.append(x.drop(columns='tab').astype('int32'))
    return pd.concat(frames,ignore_index=True)
def dist(x):
    return dict(video=len(x),mean=x.mean(),**{'P'+str(q):x.quantile(q/100) for q in [0,10,25,50,75,90,100]})
def holm(rows):
    last=0
    for j,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        last=max(last,min(1.,(len(rows)-j)*r['p']))
        r['Holm']=last
def model(label,d,kind,fs=None):
    print(label,len(d),flush=True)
    m=kind=='ME'
    keys=['upload_dt'] if m else ['user_id','date'] if kind=='MR' else ['user_id','video_id']
    h,g=fe(d,keys)
    idx=B.index.get_indexer(h.video_id)
    v=B.iloc[np.unique(idx)]
    def lookup(cols):
        return B[cols].to_numpy(float)[idx]
    def dummy(cols):
        a=pd.get_dummies(v[cols].astype('string').fillna('missing'),drop_first=True,dtype=np.int8)
        return a.to_numpy()[v.index.get_indexer(h.video_id)]
    if fs is not None:
        controls=['bin','first_level_category_id']
        if kind!='MG':controls+=['upload_type','music_type']
        X=dummy(controls)
        Z=lookup(fs)
        if kind=='MG':
            s=h.S.to_numpy()[:,None]
            X=np.column_stack([s,s*X])
            Z*=s
        else:
            X=np.column_stack([X,lookup(['vertical'])])
            if m:X=np.column_stack([X,h[Y[:3]+['lnN']]])
            else:
                days=(pd.to_datetime(h.date,format='%Y%m%d')-pd.to_datetime(B.upload_dt).iloc[idx].reset_index(drop=True)).dt.days
                X=np.column_stack([X,days])
        names=fs
    else:
        s=h.S.to_numpy()[:,None]
        c=s*lookup(['C1'])
        five=s*(lookup(['five'])==np.arange(1,5))
        X=timeX(h)
        names=['G2','G3','G4','G5']
        if kind=='five':Z=np.column_stack([five,s]);names+=['algorithm']
        if kind=='joint':Z=np.column_stack([five*c,five,s,c]);names+=['base'+str(j) for j in range(2,6)]+['algorithm','consumption_difference']
        if kind=='total':Z=s;names=['algorithm']
        if kind=='pooled':Z=np.column_stack([s,c]);names=['algorithm','consumption_difference']
        if kind=='ad':
            X=np.column_stack([s,s*(lookup(['bin'])==np.arange(1,10))])
            Z=s*lookup(['AD']);names=['ad']
    yy=['exposures'] if m else ['Y'+str(i+1) for i in range(6 if fs is not None else 3)]
    y=np.log1p(lookup(['show_cnt'])) if m else h[Y[:len(yy)]].to_numpy(float)
    z=np.column_stack([X,Z,y]).astype(float,copy=False)
    k=X.shape[1]
    del X,Z,y
    assert np.isfinite(z).all()
    rank=absorb(z,g)
    x=z[:,:k]
    gram=x.T@x
    keep=qr(gram,pivoting=True)[2][:np.linalg.matrix_rank(gram)]
    H=incidence(pd.factorize(lookup(['author_id']).ravel())[0])
    G=H.shape[0]
    meta=dict(originalN=len(d),N=len(h),video=h.video_id.nunique(),creator=G)
    def fit(target):
        ids=np.r_[keep,np.array([k+names.index(t) for t in target],int)]
        x=np.ascontiguousarray(z[:,ids])
        y=z[:,-len(yy):]
        gram=x.T@x
        assert np.linalg.matrix_rank(gram)==len(ids),(label,target,len(ids),np.linalg.matrix_rank(gram))
        inv=np.linalg.inv(gram)
        beta=inv@(x.T@y)
        scale=G/(G-1)*(len(x)-1)/(len(x)-rank-len(ids))
        out={}
        for name,b,e in zip(yy,beta.T,(y-x@beta).T):
            score=(H@(x*e[:,None]))@inv[:,len(keep):]
            f=1 if m else 100
            out[name]=Estimate(b[len(keep):]*f,score.T@score*(scale*f*f),target,G,meta)
        return out
    return fit
class Estimate:
    def __init__(self,b,V,names,G,meta):
        self.b,self.V,self.names,self.df,self.meta=b,V,names,G-1,meta
    def row(self,name,w=None,one=False):
        if w is None:w=np.eye(len(self.b))[self.names.index(name)]
        w=np.asarray(w)
        a=w@self.b
        se=np.sqrt(w@self.V@w)
        assert se>0
        t=a/se
        r=stats.t.ppf(.975,self.df)*se
        return dict(item=name,coefficient=a,SE=se,t=t,p=stats.t.sf(t if one else abs(t),self.df)*(1 if one else 2),lower=a-r,upper=a+r,**self.meta)
def raw(d,cols,ys):
    rows=[]
    for key,x in d.groupby(cols+['S']):
        rows.append(dict(zip(cols+['S'],key))|dict(exposures=len(x),video=x.video_id.nunique())|{'Y'+str(Y.index(col)+1):x[col].mean()*100 for col in ys})
    return rows
