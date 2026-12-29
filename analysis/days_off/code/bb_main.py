"""Build the sample first. Run rebins.py before main, rest or gain."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'bb_main.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Build the sample first. Run rebins.py before main, rest or gain.\nUsage: python bb_main.py build | main | rest | gain')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import os
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
import sys, json, time, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
sys.stdout.reconfigure(encoding="utf-8")
HERE = _module / 'cache'
DATA = HERE.parents[2] / "data/KuaiRand/Pure/KuaiRand-Pure/data"
OFF = {20220423, 20220430, 20220501, 20220502, 20220503, 20220504, 20220508}
LOW = np.array([8, 15, 25, 41, 63, 81, 100, 129, 169, 232])
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)



def build():
    cols = ["user_id", "video_id", "date", "hourmin", "is_click", "tab"]
    R = pd.read_csv(DATA / "log_random_4_22_to_5_08_pure.csv", usecols=cols)
    S1 = pd.read_csv(DATA / "log_standard_4_08_to_4_21_pure.csv", usecols=["video_id", "tab"])
    S2 = pd.read_csv(DATA / "log_standard_4_22_to_5_08_pure.csv", usecols=cols)
    R, S1, S2 = (x[x.tab == 1].drop(columns="tab") for x in (R, S1, S2))
    b = pd.read_csv(DATA / "video_features_basic_pure.csv", usecols=["video_id", "author_id", "video_type", "video_duration"])
    b["sec"] = b.video_duration / 1000
    b = b[(b.video_type == "NORMAL") & (b.sec >= 7)]
    sv = set(S1.video_id) | set(S2.video_id)
    b = b[b.video_id.isin(set(R.video_id)) & b.video_id.isin(sv)]
    lo, hi = b.sec.quantile([.01, .99])
    b = b[(b.sec >= lo) & (b.sec <= hi)].copy()
    b["g"] = pd.qcut(b.sec, 10, labels=False)
    say("video", len(b), "creator", b.author_id.nunique(), "duration_range", round(b.sec.min(), 2), round(b.sec.max(), 2))
    print("   lower_edges", b.groupby("g").sec.min().round(1).tolist(), " group_video_counts", b.groupby("g").size().tolist())
    out = []
    for x, a in ((R, 0), (S2, 1)):
        x = x.merge(b[["video_id", "author_id", "sec", "g"]], on="video_id")
        x["algo"] = a
        out.append(x)
    say("random_exposures", len(out[0]), "viewer", out[0].user_id.nunique(), "|common_algorithm_exposures", len(out[1]))
    d = pd.concat(out, ignore_index=True)
    d["hour"] = d.hourmin // 100
    d["off"] = d.date.isin(OFF).astype("int8")
    d.drop(columns="hourmin").to_parquet(HERE / "sample.parquet")



def absorb(Z, a, b, tol=1e-9, itmax=3000):
    a = pd.factorize(a)[0]; b = pd.factorize(b)[0]; n = len(a); ix = np.arange(n)
    A = sparse.csr_matrix((np.ones(n), (a, ix))); B = sparse.csr_matrix((np.ones(n), (b, ix)))
    X = (A @ B.T).tocsr(); Xt = X.T.tocsr()
    na = np.asarray(A.sum(1)); nb = np.asarray(B.sum(1))
    sa, sb = A @ Z, B @ Z
    fa = sa / na
    for it in range(itmax):
        fb = (sb - Xt @ fa) / nb
        new = (sa - X @ fb) / na
        err = np.abs(new - fa).max(); fa = new
        if err < tol:
            break
    fb = (sb - Xt @ fa) / nb
    return Z - fa[a] - fb[b], it + 1


def ols(X, y, clusters):
    XtX = X.T @ X
    assert np.linalg.matrix_rank(XtX, tol=1e-6 * np.abs(np.diag(XtX)).max()) == X.shape[1], "rank_deficient"
    A = np.linalg.inv(XtX); beta = A @ (X.T @ y); e = y - X @ beta
    V = {}
    for name, c in clusters.items():
        c = pd.factorize(c)[0]; G = c.max() + 1
        s = np.zeros((G, X.shape[1])); np.add.at(s, c, X * e[:, None])
        V[name] = A @ (s.T @ s) @ A * G / (G - 1)
    return beta, V


def dum(x, drop=True):
    lv = np.sort(pd.unique(x))[1 if drop else 0:]
    return np.column_stack([(x == k).astype(float) for k in lv]), lv


def test(d, trend=False, label=""):
    """Viewer-by-length and video fixed effects with date and hour indicators."""
    long = (d.g.to_numpy() >= 7).astype(float); off = d.off.to_numpy(float); y = d.is_click.to_numpy(float)
    vl = d.user_id.to_numpy("int64") * 2 + long.astype("int64"); vid = d.video_id.to_numpy()
    Dd, lv = dum(d.date.to_numpy()); Dh, _ = dum(d.hour.to_numpy())
    days = np.r_[np.sort(d.date.unique())]
    extra = [((d.date.map({x: i for i, x in enumerate(days)}).to_numpy(float)) * long)[:, None]] if trend else []
    Z = np.column_stack([y, off * long] + extra + [Dd, Dh])
    W, it = absorb(Z, vl, vid)
    beta, V = ols(W[:, 1:], W[:, 0], dict(viewer=d.user_id.to_numpy(), date=d.date.to_numpy()))
    r = dict(N=len(d), beta=beta[0] * 100, se_viewer=np.sqrt(V["viewer"][0, 0]) * 100, se_date=np.sqrt(V["date"][0, 0]) * 100, iters=it)
    if not trend:
        LD = Dd * long[:, None]
        W, _ = absorb(np.column_stack([y, LD, Dd, Dh]), vl, vid)
        b, V = ols(W[:, 1:], W[:, 0], dict(viewer=d.user_id.to_numpy()))
        delta = np.r_[0., b[:len(lv)]] * 100
        nl = np.array([((d.date == x) & (long == 1)).sum() for x in days]); ns = np.array([((d.date == x) & (long == 0)).sum() for x in days])
        w = 1 / (1 / nl + 1 / ns); is_off = np.isin(days, list(OFF))
        M = np.zeros((19448, 17), bool)
        for i, c in enumerate(itertools.combinations(range(17), 7)):
            M[i, list(c)] = True
        f = lambda m: (m @ (w * delta)) / (m @ w) - ((~m) @ (w * delta)) / ((~m) @ w)
        dist = f(M); obs = f(is_off[None])[0]
        r.update(stat=obs, p_perm=float((dist >= obs - 1e-12).mean()), perm_sd=dist.std(), delta=dict(zip(map(int, days), delta.round(3).tolist())))
        r["time_cost_test"] = "lower_loss_on_days_off, time_cost_supported" if obs > 0 and r["p_perm"] < .025 else "opposite_direction" if r["p_perm"] > .975 else "no_difference"
    say(label, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False))
    return r


def bygroup(d):
    off = d.off.to_numpy(float); y = d.is_click.to_numpy(float); g = d.g.to_numpy()
    Dd, _ = dum(d.date.to_numpy()); Dh, _ = dum(d.hour.to_numpy())
    GO = np.column_stack([(g == k) * off for k in range(1, 10)])
    W, _ = absorb(np.column_stack([y, GO, Dd, Dh]), d.user_id.to_numpy(), d.video_id.to_numpy())
    b, V = ols(W[:, 1:], W[:, 0], dict(date=d.date.to_numpy()))
    r = dict(beta=(b[:9] * 100).round(3).tolist(), se=(np.sqrt(np.diag(V["date"])[:9]) * 100).round(3).tolist())
    L = np.log2(d.sec.to_numpy()) * off
    W, _ = absorb(np.column_stack([y, L, Dd, Dh]), d.user_id.to_numpy(), d.video_id.to_numpy())
    b, V = ols(W[:, 1:], W[:, 0], dict(date=d.date.to_numpy(), viewer=d.user_id.to_numpy()))
    r["log2"] = dict(beta=b[0] * 100, se_date=np.sqrt(V["date"][0, 0]) * 100, se_viewer=np.sqrt(V["viewer"][0, 0]) * 100)
    t = d.groupby(["off", "g"]).is_click.agg(["mean", "size"]).unstack("off")
    r["raw"] = dict(working_day=(t["mean"][0] * 100).round(2).tolist(), day_off=(t["mean"][1] * 100).round(2).tolist(), nworking_day=t["size"][0].tolist(), nday_off=t["size"][1].tolist())
    say("daytime_groups", json.dumps(r, ensure_ascii=False)); return r


def gain(d):
    both = set(d.video_id[d.algo == 0]) & set(d.video_id[d.algo == 1])
    d = d[d.video_id.isin(both)]
    say("common_videos", len(both), "random", int((d.algo == 0).sum()), "algorithm", int((d.algo == 1).sum()))
    y = d.is_click.to_numpy(float); s = d.algo.to_numpy(float); off = d.off.to_numpy(float); g = d.g.to_numpy()
    Dd, _ = dum(d.date.to_numpy()); Da, _ = dum(d.date.to_numpy(), drop=False)
    G = np.column_stack([(g == k).astype(float) for k in range(1, 10)])
    Z = np.column_stack([y, G * s[:, None], G * (s * off)[:, None], G * off[:, None], Da * s[:, None], Dd]).astype("float64")
    W, it = absorb(Z, d.user_id.to_numpy(), d.video_id.to_numpy(), tol=1e-8)
    b, V = ols(W[:, 1:], W[:, 0], dict(creator=d.author_id.to_numpy())); V = V["creator"]
    e = np.eye(len(b)); th = lambda k: e[k - 2]; ph = lambda k: e[9 + k - 2]
    C = {"working_day 6minus1": th(6), "working_day 6minus10": th(6) - th(10), "day_off 6minus1": th(6) + ph(6), "day_off 6minus10": th(6) + ph(6) - th(10) - ph(10),
         "off_minus_work 6minus1": ph(6), "off_minus_work 6minus10": ph(6) - ph(10)}
    r = {k: dict(b=float(c @ b * 100), se=float(np.sqrt(c @ V @ c) * 100)) for k, c in C.items()}
    r["working_curve"] = np.r_[0, b[:9] * 100].round(2).tolist(); r["off_curve"] = np.r_[0, (b[:9] + b[9:18]) * 100].round(2).tolist()
    say("matching_gain", json.dumps(r, ensure_ascii=False)); return r


mode = sys.argv[1]
if mode == "build":
    build(); sys.exit()
d = pd.read_parquet(HERE / "paperbins" / "sample.parquet")
R = d[d.algo == 0].reset_index(drop=True)
day = R[(R.hour >= 9) & (R.hour <= 17)].reset_index(drop=True); eve = R[(R.hour >= 19) & (R.hour <= 22)].reset_index(drop=True)
if mode == "main":
    out = dict(daytime=test(day, label="[primary_test]daytime"), evening=test(eve, label="evening"))
elif mode == "rest":
    out = dict(all_day=test(R, label="all_day"), daytime_trend=test(day, trend=True, label="daytime_with_trend"), by_group=bygroup(day))
else:
    out = gain(d)
json.dump(out, open(_module / "results" / f"{mode}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
