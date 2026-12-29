"""Build Table D24 from the stored results for working and non-working days."""
import sys
import json
from pathlib import Path

if "--help" in sys.argv or "-h" in sys.argv:
    print(__doc__)
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engagement_tables import publish, out

out.mkdir(exist_ok=True)
source = out.parents[1] / "analysis/days_off/results"

def load(name):
    return json.loads((source / (name + ".json")).read_bytes())

main, rest, gain = load("main"), load("rest"), load("gain")
periods = []
for name, r in (("9:00 to 18:00", main["daytime"]), ("19:00 to 23:00", main["evening"]),
                ("All day", rest["all_day"])):
    periods.append([name, f"{r['N']:,}", f"{r['stat']:.2f}", f"{r['p_perm']:.3f}",
                    f"{r['beta']:.2f}", f"{r['se_viewer']:.2f}", f"{r['se_date']:.2f}"])

group = rest["by_group"]
raw = group["raw"]
groups = []
for i in range(10):
    coef = "0" if i == 0 else f"{group['beta'][i-1]:.3f} ({group['se'][i-1]:.3f})"
    groups.append([f"G{i+1}", f"{raw['nworking_day'][i]:,}", f"{raw['working_day'][i]:.2f}",
                   f"{raw['nday_off'][i]:,}", f"{raw['day_off'][i]:.2f}", coef])

def est(r):
    return f"{r['b']:.2f} ({r['se']:.2f})"

gains = [[label, est(gain[key + " 6minus1"]), est(gain[key + " 6minus10"])]
         for label, key in (("Working days", "working_day"), ("Non-working days", "day_off"),
                            ("Difference", "off_minus_work"))]
panels = [
    ("(a) Stay rate of long videos on non-working days, random exposure",
     ["Time", "Exposures", "Difference in the gap between long and shorter videos, non-working minus working days (pp)",
      "Permutation p (one-sided)", "Regression coefficient (pp)", "Standard error, clustered by viewer",
      "Standard error, clustered by date"], periods),
    ("(b) By duration group, 9:00 to 18:00",
     ["Duration group", "Exposures on working days", "Stay rate on working days (%)",
      "Exposures on non-working days", "Stay rate on non-working days (%)",
      "Coefficient of non-working days relative to G1 (pp)"], groups),
    ("(c) Recommendation gain on working and non-working days (percentage points)",
     ["Day type", "G6 minus G1", "G6 minus G10"], gains)]
publish(24, "Staying and recommendation gain on working and non-working days", panels,
    "The sample covers 22 April to 8 May 2022. The seven non-working days were 23 and 30 April and "
    "1, 2, 3, 4 and 8 May. The weekend dates 24 April and 7 May were official working days. "
    "G1 to G10 are the duration groups in Section 4.2. Long videos are in G8 to G10 (about 129 s or longer). "
    "Panel (a) includes video fixed effects, separate fixed effects for each viewer for long and shorter videos, "
    "and date and hour indicators. The permutation statistic compares the long-minus-shorter stay rate gap "
    "across the two types of day. A positive value indicates a smaller disadvantage for long videos on non-working days. "
    "The one-sided p-value tests for this reduction over all 19,448 ways of choosing seven of the 17 dates. "
    "The regression coefficient is for the interaction of long videos with non-working days. "
    "Panel (b) reports unadjusted stay rates under random exposure and interaction coefficients relative to G1, "
    "with standard errors clustered by date in parentheses. Panel (c) uses interactions in Model 3 to estimate "
    "recommendation gains separately for working and non-working days. The difference is non-working minus working days. "
    "Standard errors in parentheses are clustered by creator. pp denotes percentage points.")
