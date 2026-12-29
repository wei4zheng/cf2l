import sys
if __name__ == '__main__':
    print('Usage: python analysis/fixed_effects/code/data.py Library module. Use run_full.py in this directory.')
    sys.exit(0)
# Column keys in the local KuaiRand files.
VIDEO_KEY = 'video_id'
VIEWER_KEY = 'user_id'

import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

from local import *
import pickle,gc
seeds=dict(cap=20270401,split=20270401,viewer=20270801,author=20270802)
def dataset(tag,mode):
    path=C/(O.name+tag+mode+'.pkl')
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    b=base(tag)
    u=people(tag)
    a=pure()
    if tag=='K':
        assert read(RO/'identity.json')['same']
        if smoke:u=u.loc[k.rng(seeds['viewer']).choice(np.sort(u.index),100,replace=False)]
        ids=b.index[b.video_type.eq('NORMAL') & b.bin.ge(0)].difference(a[VIDEO_KEY],sort=False)
    else:
        if smoke:a=k.sample_authors(a,300,seeds['author'])
        ids=a[VIDEO_KEY]
    frames=[];caps={};ys=[]
    keys=['O1','O2','O3','O4'] if tag=='K' else ['O1','O3']
    # Filter each block in original order before sampling.
    valid=pd.Index(ids)
    for l in 'RS':
        rows=[]
        for q in chunks(tag,l):
            mask=q.tab.eq(1)&(valid.get_indexer(q[VIDEO_KEY])>=0)
            if smoke and tag=='K':mask &= q[VIEWER_KEY].isin(u.index)
            rows.append(q.loc[mask,cols].astype(dict(zip(cols,['int32','int32','int32','int16','int8','int8','int8','int32','int32','int8']))))
        d=pd.concat(rows,ignore_index=True)
        del rows
        caps[l]=(d.play_time_ms/1000).quantile(.99)
        if mode=='cap':d=k.cap(d,20)
        y=dict(O1=d.is_click,O2=d.long_view,O3=(d.play_time_ms/1000).clip(upper=caps[l]),O4=d.play_time_ms>=d.duration_ms)
        ys.append(np.column_stack([y[t] for t in keys]))
        frames.append(d[[VIEWER_KEY,VIDEO_KEY,'date','hourmin']])
        del y,d
    nr=len(frames[0])
    d=pd.concat(frames,ignore_index=True)
    del frames
    b=b.loc[pd.unique(d[VIDEO_KEY])]
    D=Design(d,b,u)
    del D.v,D.x
    D.bin=D.bin.astype('int8')
    data=(D,d[VIEWER_KEY].values,d[VIDEO_KEY].values,np.vstack(ys),nr,caps,keys)
    if not smoke:
        assert (nr,len(d)-nr)=={('K','cap'):(1296,5534319),('K','all'):(1296,6207956),('P','cap'):(134529,104159),('P','all'):(1062742,976978)}[tag,mode]
    with path.with_suffix('.tmp').open('wb') as f:pickle.dump(data,f,protocol=5)
    path.with_suffix('.tmp').replace(path)
    return data
