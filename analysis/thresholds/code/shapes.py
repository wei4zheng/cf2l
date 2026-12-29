import os, sys, json, subprocess, time
from pathlib import Path
for lib in ('OPENBLAS','MKL','OMP','BLIS','NUMEXPR'):
    os.environ[lib+'_NUM_THREADS']='1'
ROOT = Path(__file__).resolve().parents[1]
if "--help" in sys.argv or "-h" in sys.argv:
    print("Usage: python analysis/thresholds/code/shapes.py    Run split-sample shape tests with full controls.")
    raise SystemExit(0)
(ROOT / "results").mkdir(exist_ok=True)
here=ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'measures'/'code'))
from analysis_ag import frame, get, matrix, fit, np, pd, k

cases=['platform','3','5','7','10','10long']
keys=['Rcap','Scap','Rall','Sall']
def verdict(u,v):
    return ['undetermined','rise_only','fall_only','rise_then_fall'][int(u<.05)+2*int(v<.05)]

def write(name,s):
    p=here/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(s,encoding='utf8')
    tmp.replace(p)

def dump(name,obj):
    write(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False))

def load(p):
    return p.read_text(encoding='utf-8-sig')

def aligned(l):
    d=frame(l+'all')
    cols='user_id video_id is_click play_time_ms duration_ms tab'.split()
    name={'R':'random','S':'standard'}[l]
    a=pd.concat([q[(q.tab==1)&q.video_id.isin(d.video_id)]
        for p in sorted(k.pure.glob('log_'+name+'*'))
        for q in pd.read_csv(p,usecols=cols,chunksize=100000)],ignore_index=True)
    for mode in ('all','cap'):
        f=d if mode=='all' else frame(l+'cap')
        idx=f.idx.to_numpy()
        if mode=='all':
            np.testing.assert_array_equal(idx,np.arange(len(a)))
        for col in ['is_click','user_id','video_id']:
            np.testing.assert_array_equal(a[col].to_numpy()[idx],f[col].to_numpy(),err_msg=l+mode+' '+col)
        print(l+mode,'aligned',len(f),flush=True)
    assert not a[['play_time_ms','duration_ms']].isna().any().any()
    return a[['play_time_ms','duration_ms']]

def estimate(d,z,y):
    X=matrix(d,z)
    c=d.author_id.values
    means=fit(X,y,c)[0]['mean']*100
    r=k.shape(X,y,c,reps=50)
    u,v=map(float,(r['p_first'],r['p_last']))
    return dict(N=len(d),means_pct=means.tolist(),p_up=u,p_down=v,
                shape=verdict(u,v),peak=int(means.argmax())+1)

def check(key,r):
    assert r['shape']==('fall_only' if key[0]=='R' else 'rise_then_fall'),r
    if key=='Scap':
        assert [format(r[p],'.2g') for p in ('p_up','p_down')]==['6.7e-07','4.1e-06'],r
    expected={'Rcap':{1:19.7,10:16.0},'Scap':{1:42.6,6:52.5,10:45.6}}
    for i,m in expected.get(key,{}).items():
        assert round(r['means_pct'][i-1],1)==m,r

def run(key,a,case):
    d=frame(key)
    z=get(key+'Z')
    if case=='platform':
        y=d.is_click.to_numpy(float)
    else:
        b=a.iloc[d.idx.to_numpy()]
        t=int(case.removesuffix('long'))*1000
        p=b.play_time_ms.to_numpy()
        h=b.duration_ms.to_numpy()
        y=np.where(h<=t,p>=h,p>t).astype(float)
        if case.endswith('long'):
            keep=h>t
            d,z,y=d[keep],z[keep],y[keep]
    return estimate(d,z,y)

def worker(l):
    a=aligned(l)
    data={}
    for case in cases:
        for key in [l+'cap',l+'all']:
            start=time.monotonic()
            r=run(key,a,case)
            data.setdefault(key,{})[case]=r
            dump(l+'.partial.json',data)
            print(key,case,r,round(time.monotonic()-start,1),flush=True)
            if case=='platform':check(key,r)

def report(data):
    for key in keys:
        assert list(data[key])==cases
        check(key,data[key]['platform'])
        for case,r in data[key].items():
            m=r['means_pct']
            assert len(m)==10 and np.isfinite(m).all() and r['peak']==1+np.argmax(m)
            assert r['shape']==verdict(r['p_up'],r['p_down'])
            assert all(0<=r[p]<=1 for p in ('p_up','p_down'))
            n=data[key]['platform']['N']
            assert (0<r['N']<n if case=='10long' else r['N']==n)

def main():
    for l in 'RS':aligned(l)
    jobs=[subprocess.Popen([sys.executable,'-I','-B',__file__,l]) for l in 'RS']
    codes=[j.wait() for j in jobs]
    if any(codes):raise RuntimeError(codes)
    finish()

def finish():
    data={}
    for l in 'RS':data.update(json.loads(load(here/(l+'.partial.json'))))
    dump('shapes.json',{key:data[key] for key in keys})
    report(json.loads(load(here/'shapes.json')))
    for l in 'RS':(here/(l+'.partial.json')).unlink()

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1] in ('R','S'):worker(sys.argv[1])
    else:main()
