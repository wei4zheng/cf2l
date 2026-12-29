"""Build Tables 1 through 4 from detail tables and stored estimates."""
import csv
import json
import math
import re
import sys
from pathlib import Path

if "--help" in sys.argv or "-h" in sys.argv:
    print(__doc__)
    raise SystemExit(0)

HERE = Path(__file__).resolve().parent
ANA = HERE.parent / "analysis"
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

def read(path):
    return path.read_text(encoding="utf-8-sig")

def grids(name):
    panels = []
    grid = []
    with (HERE.parent / "details/tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if row[0] == "Notes":
                break
            if not any(row):
                if grid:
                    panels.append(grid)
                    grid = []
            elif not re.match(r"^\([a-z]\) ", row[0]):
                grid.append(row)
    if grid:
        panels.append(grid)
    return panels

def table(key, grid, note):
    width = len(grid[0])
    assert all(len(row) == width for row in grid)
    assert note.startswith("Notes: ")
    rows = grid + [[""] * width, ["Notes", note[7:]] + [""] * (width - 2)]
    path = OUT / (key.replace(" ", "") + ".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    with path.open(encoding="utf-8-sig", newline="") as f:
        assert list(csv.reader(f)) == rows
    print(key, len(grid) - 1, "rows")

def grid(head, rows):
    return [head, *rows]

bins = json.loads(read(ANA / "gain/results2/results.json"))["bins"]
edges = [round(lo) for lo, hi in bins] + [round(bins[-1][1])]
DUR = [f"{lo}–{hi}" for lo, hi in zip(edges, edges[1:])]
SHAPE = {"Fall only": "Decline", "Rise then fall": "Inverted U", "Rise only": "Rise", "Inconclusive": "Unclear"}


def pick(g, col, *keys):
    j = g[0].index(col)
    hit = [r[j] for r in g[1:] if r[:len(keys)] == list(keys)]
    assert len(hit) == 1 and hit[0] != "", (col, keys, hit)
    return re.sub(r"^-(?=\d)", "−", hit[0])


def column(g, col, rows):
    return [pick(g, col, r) for r in rows]


G = [f"G{i}" for i in range(1, 11)]


def sub(title, n):
    return [f"*{title}*"] + [""] * (n - 1)


main_n = pick(grids("TableD1")[0], "Videos", "Duration (s)")
gain_sample = json.loads(read(ANA / "gain/results2/results.json"))["all"]["meta"]
fit_sample = json.loads(read(ANA / "scales/results/results.json"))["L1"]
# Table 1
t1 = grids("TableD1")[1]
exp = lambda col: [pick(t1, col, "Random", "Up to 20"), pick(t1, col, "Algorithmic", "Up to 20")]

table("Table 1", grid(["Measure", "Definition", "Random exposure", "Algorithmic exposure"], [
    ["Stay rate (%)", "Exposures in which the viewer watched for more than 7 s, as marked by the platform’s indicator"] + exp("Stay rate (%)"),
    ["Long view (%)", "Exposures in which the viewer watched for at least 18 s, or to the end of a shorter video"] + exp("Long view (%)"),
    ["Watch time (s)", "Average playing time per exposure, capped at the 99th percentile"] + exp("Watch time (s)"),
    ["Completion (%)", "Exposures in which the viewer watched to the end of the video"] + exp("Completion (%)"),
    ["Like (%)", "Exposures in which the viewer liked the video"] + exp("Like (%)"),
    ["Exposures", "At most 20 per video under each type of exposure"] + [f"{int(x):,}" for x in exp("Exposures")],
    ["Videos", "The same videos under both types of exposure", main_n, main_n]]),
    "Notes: Means over at most 20 randomly drawn exposures per video under each type of exposure.")

# Table 2
t2, t3, t5 = grids("TableD2")[0], grids("TableD3")[0], grids("TableD5")[0]
curve = {}
for mode, name in (("Random", "curve_Rcap_O1"), ("Algorithmic", "curve_Scap_O1")):
    d = json.loads(read(ANA / "measures" / "results" / f"{name}.json"))
    m, v = [100 * x for x in d["mean"]], d["cov"]
    assert [pick(t2, g, "Stay rate (%)", mode) for g in G] == [f"{x:.1f}" for x in m], mode
    shown = [f"{x:.2f} ({100 * se:.2f})" for x, se in zip(m, d["se"], strict=True)]
    assert abs(d["d61"]["diff"] * 100 - (m[5] - m[0])) < 1e-9 and abs(d["d61"]["se"] - math.sqrt(v[5][5] + v[0][0] - 2 * v[5][0])) < 1e-12
    curve[mode] = dict(cells=shown, p=[pick(t2, c, "Stay rate (%)", mode) for c in ("Rise p", "Fall p")],
                       shape=SHAPE[pick(t2, "Pattern", "Stay rate (%)", mode)], n=f"{d['n']:,}")
gain, fit = "Fixed effects, all exposures (pp)", "Linear, fixed effects (pp)"
col3, col4 = column(t3, gain, G), column(t5, fit, G)
holm = [r for r in t3[1:] if r[0].startswith("Holm")]
p3 = [r[t3[0].index(gain)] for r in holm]
p4 = [r[t5[0].index(fit)] for r in t5[1:] if r[0] == "Holm-adjusted p (one-sided)"]
R, S = curve["Random"], curve["Algorithmic"]
rows = [[d, R["cells"][k], S["cells"][k], col3[k], col4[k]] for k, d in enumerate(DUR)]
rows += [["Intermediate minus shortest", "—", "—", pick(t3, gain, "G6 minus G1"), pick(t5, fit, "G5–G7 minus G1")],
         ["*p* (rise)", R["p"][0], S["p"][0], p3[0], p4[0]],
         ["Intermediate minus longest", "—", "—", pick(t3, gain, "G6 minus G10"), pick(t5, fit, "G5–G7 minus G10")],
         ["*p* (decline)", R["p"][1], S["p"][1], p3[1], p4[1]],
         ["Shape", R["shape"], S["shape"], "Inverted U", "Inverted U"],
         ["Exposures", R["n"], S["n"], f"{gain_sample['N']:,}", f"{fit_sample['n']:,}"], ["Videos", main_n, main_n, str(gain_sample["videos"]), str(fit_sample["videos"])]]
assert (R["shape"], S["shape"]) == ("Decline", "Inverted U")
table("Table 2", grid(["Video duration (s)", "Model 1: stay rate, random exposure (%)", "Model 2: stay rate, algorithmic exposure (%)",
                     "Model 3: recommendation gain relative to 8–15 s (pp)", "Model 4: stay rate at best minus poorest taste fit (pp)"], rows),
      "Notes: Models 1 and 2 report stay rates adjusted for the control variables, with at most 20 exposures per video. Model 3 reports the recommendation "
      "gain relative to the shortest videos (Equation (1)), and Model 4 the difference in the stay rate between the best and the poorest taste fit "
      "under random exposure. Models 3 and 4 include viewer and video fixed effects. Standard errors are in parentheses; those of Models 1 and 2 refer to the adjusted stay rate of each group. pp denotes percentage "
      "points. For Models 3 and 4, the intermediate duration is 81–100 s and the mean of the three groups from 63 to 129 s, respectively, and the "
      "*p*-values refer to the differences shown, adjusted by the Holm method (across four engagement measures in Model 3 and across the two "
      "differences in Model 4). For Models 1 and 2, the *p*-values come from the split-sample test of a rise and of a decline (Section 4.3), "
      "which does not fix the intermediate duration in advance. All *p*-values are one-sided.")

# Table 3
d15, d23, d17 = grids("TableD15"), grids("TableD23"), grids("TableD17")
t6, t7, t8 = grids("TableD6"), grids("TableD7")[0], grids("TableD8")[0]
two = lambda g, col: [pick(g, col, "G6 minus G1"), pick(g, col, "G6 minus G10")]
thr = lambda k: [pick(d23[0], "G6 minus G1", f"More than {k} s", "All"), pick(d23[0], "G6 minus G10", f"More than {k} s", "All")]
timing = [pick(d17[1], "G6 minus G1", "3"), pick(d17[1], "G6 minus G10", "3")]
cons = "Consumption-related, stay rate (pp)"
yes, no = ["Yes"], ["No"]
contrasts = json.loads(read(ANA / "content_checks/results/results.json"))["F"]["one"]["tests"][2:4]
assert len(contrasts) == 2 and all(t["diff"] > 0 and t["p"] < 0.001 for t in contrasts)
mean3 = [f"{t['diff']:.2f} ({t['se']:.2f})" for t in contrasts]
rows = ([["Model 3 of Table 2"] + two(t3, gain) + yes,
         ["Mean of 63–129 s as the intermediate duration"] + mean3 + yes,
         sub("Content of the videos", 4),
         [f"Gain varies across {pick(d15[0], 'Second-level categories', 'Categories')} second-level topic categories"] + two(d15[0], "Second-level categories") + yes,
         [f"Gain varies across {pick(d15[0], 'First-level categories and other attributes', 'Categories')} first-level categories and other features"] + two(d15[0], "First-level categories and other attributes") + yes,
         sub("Threshold for staying", 4)]
        + [[f"More than {k} s"] + thr(k) + yes for k in (3, 5, 10)]
        + [sub("Exposures", 4),
           ["At most 20 exposures per video"] + two(t3, "Fixed effects, up to 20 per video (pp)") + yes,
           ["Controls for the timing of exposures"] + timing + yes,
           sub("Consumption-related videos", 4),
           ["Stay rate"] + [pick(t7, cons, "Group 3 minus Group 1"), pick(t7, cons, "Group 3 minus Group 5")] + yes,
           sub("Other outcomes", 4),
           ["Long view"] + two(t8, "Long view, all exposures (pp)") + yes,
           ["Profile visit"] + two(t8, "Profile visit, all exposures (pp)") + yes,
           ["Like"] + two(t8, "Like, all exposures (pp)") + no])
table("Table 3", grid(["Analysis", "Intermediate minus shortest (pp)", "Intermediate minus longest (pp)", "Inverted U"], rows),
      "Notes: Each row re-estimates Model 3 of Table 2 with one change. The intermediate duration is 81–100 s, which is compared with 8–15 s and "
      "232–510 s; the second row uses the mean of the three groups from 63 to 129 s instead. The other features are upload type, format, resolution, type of music and number of hashtags. The alternative thresholds use the "
      "recorded playing time; with the threshold of 10 s, videos of up to 10 s count as stays when they were played to the end. The controls for "
      "timing are the position of the exposure in the viewing session, the time slot and the days since upload, each interacted with the duration "
      "groups. For the 894 consumption-related videos, five duration groups are used, and 63–100 s is compared with 8–25 s and 169–510 s. Standard "
      "errors in parentheses are clustered by creator, and pp denotes percentage points. All one-sided *p*-values are below 0.001, except those "
      "for likes (*p* = 1.000 and *p* = 0.014).")
assert pick(d15[0], "Second-level categories", "Categories") == "188" and pick(d15[0], "First-level categories and other attributes", "Categories") == "39"

# Table 4
creators = json.loads(read(ANA / "fixed_effects/results/K2_cap_O1.json"))["meta"]
u = t6[0]
heads = ["No fixed effects", "Viewer", "Creator", "Viewer and creator"]
rows = [[DUR[0]] + ["0"] * 4] + [[d] + [pick(u, h, G[k + 1]) for h in heads] for k, d in enumerate(DUR[1:])]
top = [DUR[int(pick(u, h, "Highest group")) - 1] for h in heads]
assert top == ["63–81", "81–100", "100–129", "63–81"]
rows += [["Highest group (s)"] + top,
         ["Highest minus shortest"] + [pick(u, h, "Highest group minus G1") for h in heads], ["*p* (rise)"] + [pick(u, h, "p (rise)") for h in heads],
         ["Highest minus longest"] + [pick(u, h, "Highest group minus G10") for h in heads], ["*p* (decline)"] + [pick(u, h, "p (fall)") for h in heads],
         ["Shape"] + [SHAPE[pick(u, h, "Classification")] for h in heads], ["Exposures"] + [pick(u, h, "Exposures") for h in heads],
         ["Creators"] + [pick(u, h, "Creators") for h in heads]]
table("Table 4", grid(["Video duration (s)", "No fixed effects", "Viewer fixed effects", "Creator fixed effects", "Viewer and creator fixed effects"], rows),
      "Notes: Stay rates under algorithmic exposure relative to the shortest videos, in percentage points, with at most 20 exposures per video. "
      "All models include the control variables except topic category, number of hashtags and text length. Standard errors in parentheses are "
      "clustered by viewer. “Highest” denotes the duration group with the highest stay rate in the respective model. The *p*-values are one-sided "
      "and come from the split-sample test described in Section 4.3, with viewers as the unit of splitting; they do not refer to the individual "
      "coefficients. The models with creator fixed effects exclude creators with a single exposure. "
      f"Of the remaining {creators['authors']:,} creators, {creators['cross_authors']:,} published videos in more than one duration group, "
      "and the comparison within creators rests on them.")
