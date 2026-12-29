"""Recover the duration sample and counts from the Pure logs."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'rebuild.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Recover the duration sample and counts from the Pure logs.\nUsage: python rebuild.py smoke | full')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
"""Only raw Pure CSVs and standard numerical libraries."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,sys
W=Path(__file__).resolve().parents[1]
P=W.parents[1]/'data/KuaiRand/Pure/KuaiRand-Pure/data'
def counts(name,lo,hi):
    sums=[]
    for file in sorted(P.glob('log_'+name+'*.csv')):
        for t in pd.read_csv(file,usecols=['tab','video_id','date'],chunksize=200000):
            rows=t.loc[(t.tab==1)&t.date.between(lo,hi),'video_id']
            sums.append(rows.value_counts())
    return pd.concat(sums).groupby(level=0).sum()
def rebuild(smoke):
    v=pd.read_csv(P/'video_features_basic_pure.csv',usecols=['video_id','author_id','video_type','video_duration']).set_index('video_id',verify_integrity=True)
    v=v.loc[(v.video_type=='NORMAL')&(v.video_duration>=7000)].copy()
    steps={'NORMAL≥7000':len(v)}
    for col,src,start,end in [('r','random',20220422,20220508),('early','standard',20220408,20220421),('late','standard',20220422,20220508)]:
        v[col]=counts(src,start,end).reindex(v.index,fill_value=0)
    v=v[(v.r>0)&(v.early+v.late>0)]
    steps['main_feed_overlap']=len(v)
    a,b=np.percentile(v.video_duration/1000,[1,99])
    v=v[(v.video_duration/1000).between(a,b)].sort_values(['video_duration','video_id']).copy()
    v['group']=np.arange(len(v))*10//len(v)
    lower=v.groupby('group').video_duration.min().tolist()
    if smoke:
        pick=np.random.default_rng(20270802).choice(np.unique(v.author_id),300,replace=False)
        v=v[v.author_id.isin(pick)]
        assert v.author_id.nunique()==300
    h=v[v.late>0]
    values=[len(v),v.author_id.nunique(),v.r.sum(),(v.early+v.late).sum(),v.early.sum(),len(h),h.author_id.nunique(),h.r.sum(),h.late.sum(),*lower]
    return dict(values=list(map(int,values)),steps=steps,trim_seconds=[a,b])
if __name__=='__main__':
    tag=sys.argv[1]
    (W/'cache'/('raw_'+tag+'.json')).write_text(json.dumps(rebuild(tag=='smoke'),ensure_ascii=False),'utf8')
