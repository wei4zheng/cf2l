import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python encoding.py    Load monthly analysis utilities for main.py.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw import *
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
            meta['dropped'][col]='all missing'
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
        v=b.loc[pd.unique(d.video_id)]
        vi=v.index.get_indexer(d.video_id).astype('int32')
        self.v=v
        z=controls(v)
        if extra:
            for c in ['past_like','past_show','past_n','age']:z[c]=v[c]
        self.parts=[(vi,encode(z,vi,self.meta))]
        if u is not None:
            people=u.loc[pd.unique(d.user_id)]
            ui=people.index.get_indexer(d.user_id).astype('int32')
            z=k.viewer(people.assign(date=20220408,hourmin=0))[users[1:]]
            self.parts.append((ui,encode(z,ui,self.meta)))
            days=pd.Series(pd.unique(d.date))
            weekend=pd.Series((pd.to_datetime(days,format='%Y%m%d').dt.dayofweek>=5).astype(int).values,index=days)
            ti=(d.hourmin//100+24*d.date.map(weekend)).to_numpy('int16')
            a=np.arange(48)%24*np.pi/12
            z=pd.DataFrame(dict(sin=np.sin(a),cos=np.cos(a),weekend=np.arange(48)//24))
            self.parts.append((ti,encode(z,ti,self.meta)))
        self.bin=v.bin.to_numpy(int)[vi]
        self.auth=v.author_id.to_numpy()[vi]
        self.x=v.X1.to_numpy()[vi]
    def z(self,i):
        return np.column_stack([a[idx[i]] for idx,part in self.parts for a in part]).astype(float,copy=False) if self.meta['columns'] else np.empty((len(self.bin[i]),0))
    def matrix(self,i,h):
        return np.column_stack([np.eye(h)[self.bin[i]],self.z(i)])
