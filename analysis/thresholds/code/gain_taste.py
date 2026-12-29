import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if "--help" in sys.argv or "-h" in sys.argv:
    print("Usage: python analysis/thresholds/code/gain_taste.py    Estimate recommendation gain, taste fit and random trends.")
    raise SystemExit(0)
(ROOT / "results").mkdir(exist_ok=True)
code = ROOT.parent / "content_checks/code"
dst = ROOT / "results/gain_taste.json"
sys.path.insert(0, str(code))
sys.stdout.reconfigure(encoding="utf-8")
from infer import *
t0 = time.time()
cols = "user_id video_id is_click tab play_time_ms duration_ms".split()
vids = pd.unique(v); frames = []
for mode in ["random", "standard"]:
    for path in sorted(P.glob("log_" + mode + "*.csv")):
        for q in pd.read_csv(path, usecols=cols, chunksize=300000):
            frames.append(q[(q.tab == 1) & q.video_id.isin(vids)])
z0 = pd.concat(frames, ignore_index=True); del frames
for col, x in zip(("user_id", "video_id", "is_click"), (u, v, Y[:, 0])): np.testing.assert_array_equal(z0[col], x)
pt, du = z0.play_time_ms.to_numpy(), z0.duration_ms.to_numpy(); del z0
stay = {T: np.where(du <= T * 1000, pt >= du, pt > T * 1000) for T in (3, 5, 7, 10)}
np.testing.assert_array_equal(stay[7], play)
print("Read", len(pt), "exposures_in", round(time.time() - t0), "seconds", flush=True)
m2 = np.load(fine / "cache/M2.npy")
res = {}
def brief(q): return [dict(diff=round(float(t["diff"]), 3), se=round(float(t["se"]), 3), t=round(float(t["t"]), 2), p=float(t.get("holm", t["p"]))) for t in q["one"]["tests"]]
def gain(rows, y):
    i, h, d = prune(rows); z = pdesign(i, [0]); z[:, -1] = y[i]
    _, _, g = project(z, h, d); q, _ = linear(i, z, ferank(g), "gain"); return q
def taste(rows, m, y):
    i, h, d = prune(rows); z = np.column_stack([E[binid[i]] * m[i, None], y[i]])
    _, _, g = project(z, h, d); q, _ = linear(i, z, ferank(g), "taste"); return q
def rand(rows, y):
    i = rows[np.bincount(u[rows])[u[rows]] > 1]; h = ids(u[i]); H = incidence(h)
    z = np.column_stack([E[binid[i], 1:]] + [x[ix[i]] for ix, parts in D.parts[::2] for x in parts] + [y[i]])
    z -= ((H @ z) / np.bincount(h)[:, None])[h]; q, _ = linear(i, z, H.shape[0], "random"); return q
capped = np.r_[cap(r), cap(S)]
long10 = du > 10000
for T, keep in ((7, None), (3, None), (5, None), (10, None), ("10*", long10)):
    y = stay[10 if T == "10*" else T]; f = (lambda a: a) if keep is None else (lambda a: a[keep[a]])
    out = dict(gain=gain(f(both), y), cap=gain(f(capped), y), taste=taste(f(R[np.isfinite(M[R])]), M, y), fine=taste(f(R[np.isfinite(m2[R])]), m2, y), random=rand(f(R), y))
    k = binid[f(both)]; a = f(both) >= n; yy = y[f(both)]
    out["raw"] = dict(random=[round(100 * yy[(k == g) & ~a].mean(), 1) for g in range(10)], algo=[round(100 * yy[(k == g) & a].mean(), 1) for g in range(10)])
    res[str(T)] = out
    print(f"\n### Threshold {T} seconds   {round(time.time() - t0)} seconds")
    for key in ("gain", "cap", "taste", "fine", "random"): print(" ", key, "N", out[key]["N"], "videos", out[key]["videos"], brief(out[key]), "passed" if out[key]["one"]["passed"] else "failed", flush=True)
    print("  Gain", np.round(out["gain"]["one"]["beta"], 2).tolist()); print("  Taste", np.round(out["taste"]["one"]["beta"], 2).tolist())
    print("  Random", out["raw"]["random"], "\n  Algorithmic", out["raw"]["algo"], flush=True)
dst.write_text(json.dumps(res, ensure_ascii=False, default=lambda x: x.tolist()), "utf-8")
