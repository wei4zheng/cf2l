"""Construct video-level differences between exposure modes."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'build.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Construct video-level differences between exposure modes.\nUsage: python build.py')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
from pathlib import Path
import pandas as pd
import numpy as np
W=Path(__file__).resolve().parents[1]
P=W.parents[1]/'data/KuaiRand/Pure/KuaiRand-Pure/data'
cols='video_id author_id video_duration video_type upload_type music_type server_height server_width'.split()
v=pd.read_csv(P/'video_features_basic_pure.csv',usecols=cols).set_index('video_id',verify_integrity=True)
v=v[(v.video_type=='NORMAL') & (v.video_duration>=7000)]
for key,name in [('r','random'),('a','standard')]:
    parts=[]
    for p in sorted(P.glob('log_'+name+'*.csv')):
        for d in pd.read_csv(p,usecols='tab date video_id is_click long_view'.split(),chunksize=200000):
            d=d[(d.tab==1)&d.date.between(20220408,20220508)]
            late=d.date>=20220422
            q=d[late]
            assert q[['is_click','long_view']].isin([0,1]).all().all()
            z=q.groupby('video_id').agg(n=('date','size'),c=('is_click','sum'),l=('long_view','sum')).add_suffix('_'+key)
            if key=='a':
                z=z.join(d[~late].video_id.value_counts().rename('early'),how='outer')
            parts.append(z)
    v=v.join(pd.concat(parts).groupby(level=0).sum().astype('int64').reindex(v.index,fill_value=0))
v=v[(v.n_r>0)&(v.early+v.n_a>0)]
x=v.video_duration/1000
v=v[x.between(*np.percentile(x,[1,99]))].sort_values(['video_duration','video_id'])
v=v[v.n_a>0].copy()
counts=[len(v),v.author_id.nunique(),int(v.n_r.sum()),int(v.n_a.sum())]
print(counts,flush=True)
assert counts==[5465,4871,861598,211807] and v.author_id.notna().all()
v['seconds']=v.video_duration/1000
v['Y1']=100*(v.c_a/v.n_a-v.c_r/v.n_r)
v['Y2']=np.log((v.c_a+.5)/(v.n_a-v.c_a+.5))-np.log((v.c_r+.5)/(v.n_r-v.c_r+.5))
v['Y3']=100*(v.l_a/v.n_a-v.l_r/v.n_r)
v.to_pickle(W/'cache/videos.pkl')
