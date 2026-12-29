"""Count exposures by tab in the unfiltered KuaiRand-Pure random log."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "data/KuaiRand/Pure/KuaiRand-Pure/data"
with (data / "log_random_4_22_to_5_08_pure.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = csv.reader(f)
    tab = next(rows).index("tab")
    counts = Counter(int(row[tab]) for row in rows)

total = sum(counts.values())
result = {"total": total, "tabs": dict(sorted(counts.items())), "main_percent": 100 * counts[1] / total}
out = HERE.parent / "results/random_tabs.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
