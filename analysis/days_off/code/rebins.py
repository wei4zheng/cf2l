"""Sort by duration and video identifier to reproduce the paper groups."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'rebins.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Sort by duration and video identifier to reproduce the paper groups.\nUsage: python rebins.py')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import sys, runpy, json, numpy as np, pandas as pd
from pathlib import Path
W = _module / "cache"; d = pd.read_parquet(W / "sample.parquet")
b = d.drop_duplicates("video_id")[["video_id", "sec"]].sort_values(["sec", "video_id"]).reset_index(drop=True)
g = np.arange(len(b)) * 10 // len(b)
d["g"] = d.video_id.map(dict(zip(b.video_id, g))).astype(int)
o = W / "paperbins"; o.mkdir(exist_ok=True)
d.to_parquet(o / "sample.parquet")
print("group_video_counts", np.bincount(g).tolist())
