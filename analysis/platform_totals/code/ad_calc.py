import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python ad_calc.py    Compute monthly ad outcomes by duration quintile.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from raw import *
q=pd.read_pickle(C/"ad_stat1k.pkl")
q["x"]=q.video_duration/1000; q=q.sort_values(["x","video_id"]).reset_index(drop=True); q["g"]=np.arange(len(q))*5//len(q)
for c in ("show_cnt","valid_play_cnt","like_cnt"):
    m=q[c]*q["counts"]; print(c,"maximum rounding error",float((m-m.round()).abs().max())); q["M_"+c]=m.round()
def tab(e,v,l):
    s=np.log1p(q[e]).groupby(q.g).mean(); u=q[q[e]>=20]
    return dict(exposure=s.tolist(),N=len(u),valid=(100*u[v]/u[e]).groupby(u.g).mean().tolist(),like=(100*u[l]/u[e]).groupby(u.g).mean().tolist())
k.save(W/'results/ads.json',dict(month=tab("M_show_cnt","M_valid_play_cnt","M_like_cnt"),n=len(q)))
