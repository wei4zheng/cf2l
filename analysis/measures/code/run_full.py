import sys
if __name__ == '__main__' and '--help' in sys.argv:
    print('Usage: python analysis/measures/code/run_full.py [--workers N]    Resume outcome analyses with up to N workers (default 1).')
    sys.exit(0)
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ag import *
from prepare import *
import subprocess,traceback
def log(*args):
    with (O/'run.log').open('a',encoding='utf8') as f:print(time.ctime(),*args,file=f)
def record(name,err):
    p=O/'errors.json'
    e=read(p) if p.exists() else {}
    if err:e[name]=err
    else:e.pop(name,None)
    save('errors',e)
    log(name,err or 'OK')
workers_limit = int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else 1
if workers_limit < 1:raise SystemExit('Expected a positive worker count')
def jobs(tasks,workers=4):
    workers=min(workers,workers_limit)
    todo=[t for t in tasks if not (O/(t+'.json')).exists()]
    active={}
    waiting=False
    while todo or active:
        for p,t in list(active.items()):
            if p.poll() is not None:
                del active[p]
                record(t,(C/(t+'.err')).read_text('utf8') if p.returncode and (C/(t+'.err')).exists() else f'exit {p.returncode}' if p.returncode or not (O/(t+'.json')).exists() else None)
        free=psutil.virtual_memory().available
        if todo and len(active)<workers and free<2.5*2**30 and not waiting:
            log('Waiting for available memory',free)
            waiting=True
        if todo and len(active)<workers and free>=2.5*2**30:
            waiting=False
            t=todo.pop(0)
            log('start',t)
            try:
                with (O/'run.log').open('a',encoding='utf8') as f:
                    p=subprocess.Popen([sys.executable,'-I','-B',__file__,'--job',t]+(['--smoke'] if small else []),stdout=f,stderr=f,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0))
                active[p]=t
            except Exception:record(t,traceback.format_exc())
        time.sleep(.5)
def worker(t):
    if t.startswith('test_'):test(*t[5:].rsplit('_',1))
    elif t=='exposure_sample':prepareA()
    elif t=='video_sample':prepareB()
    else:
        from analysis_ag import compute
        compute(t)
def main():
    if '--job' in sys.argv:
        t=sys.argv[2]
        try:worker(t)
        except Exception:
            (C/(t+'.err')).write_text(traceback.format_exc(),'utf8')
            raise
        return
    log('full',sys.argv[1:])
    if (O/'done.json').exists():(O/'done.json').replace(C/'previous_done.json')
    save('errors',{})
    try:
        if not (W/'cache/counts.json').exists() or not (W/'cache/stat.pkl').exists():counts()
        save('non_normal',read(W/'cache/counts.json'))
    except Exception:record('non_normal',traceback.format_exc())
    jobs(['exposure_sample','video_sample'])
    tests_all=['test_'+q+'_'+l for l in ('cv','linear') for q in tests if q.startswith(('Rcap','Scap'))]
    finish(tests_all)


def inventory():
    from analysis_ag import groups,MUSIC
    if not (O/'exposure_sample.json').exists():return []
    info=read(O/'exposure_sample.json')
    ok=min(r['hate'] for r in info.values())>=200
    g=groups+(['music','silent'] if MUSIC else [])
    return [f'curve_{l}{mode}_{q}' for mode in ['all','cap'] for l in 'RS' for q in ['O'+str(i) for i in range(1,11 if ok else 10)]+g]
def finish(tests_all):
    from analysis_ag import adjust,comparisons,MUSIC
    music='--music' in sys.argv
    if music and not MUSIC:raise ValueError('Define MUSIC first')
    if not music:
        jobs(['viewers','profile']+['video_'+q for q in bs]+['within_'+q for q in ['valid','like_total','show']])
        jobs(['attenuation_'+q for q in interactions]+['matching_cap'])
        jobs(['matching_all'],1)
    curves=inventory()
    if music:
        jobs([q for q in curves if q.endswith(('_music','_silent'))])
    else:
        jobs([q for q in curves if 'all_' in q],2)
        jobs([q for q in curves if 'cap_' in q]+tests_all)
    for m in ['all','cap']:
        for fn in [adjust,comparisons]:
            try:
                fn(m)
                record(fn.__name__+m,None)
            except Exception:record(fn.__name__+m,traceback.format_exc())
    if not read(O/'errors.json') and all((O/(t+'.json')).exists() for t in tests_all+curves):
        save('done',dict(time=time.ctime(),smoke=small,music=bool(MUSIC),tests=len(tests_all),curves=len(curves)))
        log('done')
    else:
        log('Incomplete. See errors.json')
        sys.exit(1)


if __name__=='__main__':main()
