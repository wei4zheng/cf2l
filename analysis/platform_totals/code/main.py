import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python main.py    Compute monthly totals and advertising statistics.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from estimate import estimate, W, C, read, k
import subprocess
monthly=estimate()
errors={tag:read(C/f'month/{tag}_error.json') for tag in 'KP'}
k.save(W/'results/results.json',dict(monthly=monthly,errors=errors))
for step in ('ad_stat','ad_calc'):
    subprocess.run([sys.executable,'-I','-B',str(W/'code'/(step+'.py'))],check=True)
