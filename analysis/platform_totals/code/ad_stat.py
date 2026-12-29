import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python ad_stat.py    Collect advertising statistics with record counts.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw import *
import tarfile
b=pd.concat([pd.read_pickle(p) for p in sorted(B.glob("video_features_basic_1k_*.pkl"))])
b=b[(b.video_type=="AD")&(b.video_duration>0)].drop_duplicates("video_id"); print("Ads",len(b),flush=True)
ids=pd.Index(b.video_id); cols=["video_id","counts","show_cnt","valid_play_cnt","like_cnt"]; out=[]
with tarfile.open(k.archive, mode="r|gz", bufsize=1<<20) as t:
    for m in t:
        if "video_features_statistic" in m.name:
            class F:
                def __init__(s,f): s.f=f
                def read(s,n=-1): return s.f.read(n)
                def __iter__(s): return iter(s.f)
            for c in pd.read_csv(F(t.extractfile(m)), usecols=cols, chunksize=200000): out.append(c[c.video_id.isin(ids)])
            break
q=pd.concat(out).drop_duplicates("video_id").merge(b[["video_id","author_id","video_duration"]],on="video_id")
put(C/'ad_stat1k.pkl',q)
