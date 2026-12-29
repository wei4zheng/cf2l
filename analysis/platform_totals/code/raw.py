import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python raw.py    Collect the creator sample and statistics.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as k
import json
np,pd=k.np,k.pd
W=k.root
C=W/'cache'
C.mkdir(exist_ok=True,parents=True)
(W/'results').mkdir(exist_ok=True)
S=W.parent
A=S/'kuai/cache'
B=S/'replication/cache'
cols='show_cnt like_cnt comment_cnt share_cnt follow_cnt valid_play_cnt play_cnt complete_play_cnt long_time_play_cnt'.split()
def read(p):return json.loads(p.read_text('utf8'))
def put(p,v):
    v.to_pickle(p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
def parts():
    for n,L in read(B/'manifest.json').items():
        if n.startswith('video_features_basic'):
            for x in L:yield pd.read_pickle(B/(x+'.pkl'))
def collect():
    if not (C/'basic.pkl').exists():
        freq=pd.Series(dtype='int64')
        for q in parts():freq=freq.add(k.basic(q).author_id.value_counts(),fill_value=0)
        pool=np.sort(freq[freq>=40].index.to_numpy())
        ids=k.rng(20270402).choice(pool,2000,replace=False)
        v=pd.concat([k.basic(q[q.author_id.isin(ids)]) for q in parts()],ignore_index=True)
        assert v.author_id.nunique()==2000
        print(len(pool),len(v),flush=True)
        put(C/'basic.pkl',v)
    keep=pd.Index(pd.read_pickle(C/'basic.pkl').video_id)
    if not (C/'raw.pkl').exists():
        chunks=[]
        for i,q in enumerate(k.stream('statistic',['video_id','counts']+cols)):
            chunks.append(q[q.video_id.isin(keep)])
            if i%10==0:print(i,flush=True)
        put(C/'raw.pkl',pd.concat(chunks,ignore_index=True))
if __name__=='__main__':collect()