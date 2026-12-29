import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/fixed_effects/code/run_full.py Resume fixed effects estimates sequentially.')
    sys.exit(0)
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from jobs import *

def main():
    while psutil.virtual_memory().available<3*2**30:time.sleep(10)
    try:
        log('smoke' if smoke else 'full')
        jobs()
        from report import report
        report()
        log('done')
    except Exception:
        err=get('errors') if file('errors').exists() else {}
        err['runner']=traceback.format_exc()
        save('errors',err)
        log(err['runner'])
        raise
if __name__=='__main__':main()
