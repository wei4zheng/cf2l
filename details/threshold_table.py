"""Build Table D23 from the three aggregate threshold analyses."""
import sys
import json
from pathlib import Path

if "--help" in sys.argv or "-h" in sys.argv:
    print(__doc__)
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engagement_tables import publish, out

out.mkdir(exist_ok=True)
source = out.parents[1] / "analysis/thresholds/results"
def load(name):
    return json.loads((source / (name + ".json")).read_bytes())

GAIN = load("gain_taste")
FULL = load("shapes")
FE = {}
for key, result in load("viewer_shapes").items():
    side, mode, t = key.split("_")
    FE.setdefault(side[1] + mode, {})[t] = dict(
        p_up=result["p_rise"], p_down=result["p_fall"], shape=result["shape"])

WORD = {"rise_then_fall": "Rise then fall", "rise_only": "Rise only",
        "fall_only": "Fall only", "undetermined": "Inconclusive"}
def pv(p):
    return "<0.001" if p < .0005 else "1.000" if p > .9995 else f"{p:.3f}"

def est(r):
    return f"{r['diff']:.2f} ({r['se']:.2f})"

def cell(r):
    return f"{WORD[r['shape']]} ({pv(r['p_up'])}; {pv(r['p_down'])})"

def curves(data):
    return [[name, *(cell(data[k][t]) for k in ("Rcap", "Rall", "Scap", "Sall"))]
            for t, name in labels.items()]

labels = {"3": "More than 3 s", "5": "More than 5 s", "7": "More than 7 s",
          "10": "More than 10 s", "10long": "More than 10 s, longer videos only"}
gain, taste = [], []
for t, name in labels.items():
    record = GAIN["10*" if t == "10long" else t]
    for key, per in (("gain", "All"), ("cap", "Up to 20")):
        model = record[key]
        x, y = model["one"]["tests"]
        gain.append([name, per, est(x), f"{x['t']:.2f}", est(y), f"{y['t']:.2f}",
                     f"{model['N']:,}", str(model["videos"])])
    taste.append([name, *(v for key in ("taste", "fine")
                          for r in record[key]["one"]["tests"] for v in (est(r), pv(r["holm"])))])
shape_head = ["Threshold", "Random, up to 20", "Random, all", "Algorithmic, up to 20", "Algorithmic, all"]
panels = [
    ("(a) Recommendation gain (percentage points)",
     ["Threshold", "Per video", "G6 minus G1", "t", "G6 minus G10", "t", "Exposures", "Videos"], gain),
    ("(b) Shape of the curves with the full set of controls", shape_head, curves(FULL)),
    ("(c) Shape of the curves with viewer fixed effects", shape_head, curves(FE)),
    ("(d) Taste fit and staying under random exposure (percentage points)",
     ["Threshold", "First measure: G5–G7 minus G1", "p", "G5–G7 minus G10", "p",
      "Finer measure: G5–G7 minus G1", "p", "G5–G7 minus G10", "p"], taste)]
publish(23, "Other thresholds for staying", panels,
    "G1 to G10 denote duration groups 1 to 10, defined as in Section 4.2. An exposure counts as a stay when its recorded playing "
    "time exceeds the threshold; for a video that is not longer than the threshold, it counts when the video was played to the end. “Longer videos "
    "only” excludes videos of up to 10 s and leaves the duration groups unchanged. “Up to 20” retains at most 20 exposures per video. Panel (a): "
    "versions of Model 3 (Equation (1)), with standard errors in parentheses clustered by creator. Panels (b) and (c): classification by the shape test "
    "of Section 4.3, with the one-sided p-values for the rise and for the fall in parentheses. Panel (b) uses the controls of "
    "Models 1 and 2, and Panel (c) viewer fixed effects and the reduced set of controls, as in Table D6b. Panel (d): versions of Model 4 "
    f"with viewer and video fixed effects, with standard errors in parentheses clustered by viewer and Holm-adjusted one-sided p-values; "
    f"{GAIN['7']['taste']['users']:,} viewers for the first measure and {GAIN['7']['fine']['users']:,} for the finer measure.")
