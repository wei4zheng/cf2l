import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python run.py    Run all content and inference checks in order.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import subprocess, json, csv
here=Path(__file__).resolve().parent
cache=here.parent/'cache'
out=here.parent/'results'
for step in 'benchmark logs gain taste peak check_more curves'.split():
    subprocess.run([sys.executable,'-I','-B',str(here/(step+'.py'))],check=True)
keys='gate base cap coverage A1 A2 A3h A4base A4 linear logit LP fine C1 C1cap C2 C3 C4 D ame_logit ame_fineLL ame_sameLL fineLL sameLL F crosscheck'.split()
results={key:json.loads((cache/(key+'.json')).read_bytes()) for key in keys}
fine=here.parents[1]/'fine_taste/results/results.json'
results['matched_linear_tests']=json.loads(fine.read_bytes())['matched_M2']['L1']['pair']
with (out/'topic_coverage.csv').open(encoding='utf-8-sig',newline='') as stream:
    rows=list(csv.reader(stream))[1:]
counts=[list(map(int,row[1:])) for row in rows]
assert counts==results['coverage']['counts']
assert list(map(sum,zip(*counts)))==results['D']['nv']
(out/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
