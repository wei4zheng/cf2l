import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/replication/code/run_full.py [--workers 1|2]    Resume replication and run split tests (default 1).')
    sys.exit(0)
import sys,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analysis_ah import *
from tests_ah import test
def log(*a):
    with (O/'run.log').open('a',encoding='utf8') as f:print(time.ctime(),*a,file=f)
def job(name,fn,*args):
    log('start',name)
    try:
        fn(*args)
        errors.pop(name,None)
        log('OK',name)
    except Exception:
        errors[name]=traceback.format_exc()
        print(errors[name],flush=True)
        log('ERROR',name,errors[name])
    save('errors',errors)
errors={}
def curves():
    for t in 'KP':job('series_'+t,run_tag,t,job)
if __name__=='__main__' and '--curves' in sys.argv:curves()
import subprocess,tempfile,hashlib
from report import rules,get
def wait_free():
    while psutil.virtual_memory().available<2.5*2**30:time.sleep(5)
workers = int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else 1
if workers not in (1,2):raise SystemExit('Expected 1 or 2 workers')
def launch_tests():
    from encoding import make_test
    make_test().close()
    active={}
    for unit in ['viewer','author']:
        if all(exists(f'test_{unit}_{m}') for m in ['cv','linear']):continue
        wait_free()
        log('start',unit)
        with (O/'run.log').open('a',encoding='utf8') as f:
            active[unit]=subprocess.Popen([sys.executable,'-I','-B',__file__,'--unit',unit]+(['--smoke'] if smoke else []),stdout=f,stderr=f,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
        if workers==1:active[unit].wait()
    for u,p in active.items():
        rc=p.wait()
        if rc:
            p=C/(O.name+'_'+u+'_errors.json')
            errors[u]=read(p) if p.exists() else f'exit {rc}. See run.log'
        log('exit',u,rc)
def finish_run():
    job('rules',rules)
    if errors:raise RuntimeError(list(errors))
    save('done',dict(smoke=smoke,time=time.ctime(),splits=80))
    log('done')
def main():
    if '--unit' in sys.argv:
        unit=sys.argv[sys.argv.index('--unit')+1]
        for m in ['cv','linear']:
            try:test(unit,m)
            except Exception:errors[m]=traceback.format_exc();print(errors[m],flush=True)
        if errors:
            k.save(C/(O.name+'_'+unit+'_errors.json'),errors)
            sys.exit(1)
        return
    if exists('done'):return
    log('full',sys.argv[1:])
    try:
        ingest()
        identity()
    except Exception:
        errors['preflight']=traceback.format_exc()
        save('errors',errors)
        log(errors)
        raise
    curves()
    job('splits',launch_tests)
    finish_run()
if __name__=='__main__' and '--curves' not in sys.argv:main()
