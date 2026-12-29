import sys
if __name__ == '__main__':
    print('Usage: python analysis/replication/code/source.py Library module. Use run_full.py in this directory.')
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
def dump(d,n):
    p=C/(n+'.pkl')
    d.to_pickle(p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
def ingest():
    p=C/'manifest.json'
    if p.exists():return read(p)
    files={}
    with tarfile.open(k.archive,'r|gz',bufsize=2**20) as tf:
        for m in tf:
            n=Path(m.name).name
            if not m.isfile() or not n.endswith('.csv') or n.startswith('.'):continue
            print(n,flush=True)
            cols=dict(video_features_basic_1k=basic,video_features_statistic_1k=stat,user_features_1k=users).get(n[:-4])
            if not cols and not n.startswith('log_'):continue
            with tf.extractfile(m) as f:
                class Reader:
                    def read(self,n=-1):return f.read(n)
                files[n]=[]
                for i,d in enumerate(pd.read_csv(Reader(),usecols=cols,chunksize=200000)):
                    if not cols:
                        for col in d:d[col]=pd.to_numeric(d[col],downcast='integer')
                    key=n[:-4]+'_'+str(i)
                    dump(d,key)
                    files[n].append(key)
    assert len(files)==6,files.keys()
    k.save(p,files)
    return files
def table(t):
    return pd.concat([pd.read_pickle(C/(i+'.pkl')) for n,parts in ingest().items() if n.startswith(t) for i in parts],ignore_index=True)
def identity():
    a=pd.read_csv(k.pure/'video_features_basic_pure.csv',usecols=basic).set_index(VIDEO_KEY)
    b=table('video_features_basic').set_index(VIDEO_KEY)
    assert a.index.is_unique and b.index.is_unique
    a=a.loc[a.index.intersection(b.index)]
    b=b.loc[a.index]
    rates={c:(a[c]==b[c]).mean() for c in basic[1:7]}
    same=rates['video_duration']>=.95
    v=dict(n=len(a),rates=rates,same=same,bins=bins)
    print(v,flush=True)
    k.save(C/'identity.json',v)
    assert not same or min(rates[c] for c in basic[2:6])>=.95
    return v
