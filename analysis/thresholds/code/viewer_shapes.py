import os, sys, json, tempfile, gc
from pathlib import Path
for key in 'OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS NUMBA_NUM_THREADS BLIS_NUM_THREADS'.split():
    os.environ[key]='1'
ROOT = Path(__file__).resolve().parents[1]
if "--help" in sys.argv or "-h" in sys.argv:
    print("Usage: python analysis/thresholds/code/viewer_shapes.py    Run split-sample tests with viewer fixed effects.")
    raise SystemExit(0)
(ROOT / "results").mkdir(exist_ok=True)
OUT=ROOT/'results'
FE=ROOT.parent/'fixed_effects'
PUBLIC=FE/'code'
(ROOT/'cache').mkdir(exist_ok=True)
sys.path.insert(0,str(FE/'code'))
import local as L
scratch=tempfile.TemporaryDirectory(dir=ROOT/'cache')
os.environ['NUMBA_CACHE_DIR']=scratch.name
sys.path.insert(0,str(PUBLIC))
import jobs as J, data, fit, within
for m in (J,data,fit,within):
    assert Path(m.__file__).parent==PUBLIC
np,pd=L.np,L.pd
dest=OUT/'viewer_shapes.json'
labels=['undetermined','rise_only','fall_only','rise_then_fall']
original=labels

def write(path,text):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(text,encoding='utf8')
    tmp.replace(path)

def sample(mode,valid):
    assert (FE/'cache'/f'resultsP{mode}.pkl').is_file()
    D,u,v,Y,nr,caps,keys=data.dataset('P',mode)
    pieces=[]
    for stream in 'RS':
        d=pd.concat([q.loc[q.tab.eq(1)&q.video_id.isin(valid),L.cols] for q in L.chunks('P',stream)],ignore_index=True)
        if mode=='cap':
            d=L.k.cap(d,20)
        assert len(d)==(nr if stream=='R' else len(u)-nr)
        pieces.append(d)
    d=pd.concat(pieces,ignore_index=True)
    for col,ref in [('is_click',Y[:,keys.index('O1')]),('user_id',u),('video_id',v)]:
        np.testing.assert_array_equal(d[col].to_numpy(),ref,err_msg=mode+' '+col)
    print(mode,len(d),'aligned',flush=True)
    play,ms=d.play_time_ms.to_numpy(),d.duration_ms.to_numpy()
    ts=[3000,5000,7000,10000]
    y=np.column_stack([Y[:,keys.index('O1')]]+[np.where(ms<=t,play>=ms,play>t) for t in ts])
    return (D,u,v,y,nr,caps,['O1','3','5','7','10']),ms

def calculate():
    valid=L.pure().video_id
    samples={mode:sample(mode,valid) for mode in ['cap','all']}
    out={}
    for mode,(base,ms) in samples.items():
        for model in ['PR','PS']:
            for long in [False,True]:
                name=model+'_'+mode
                folder=Path(scratch.name)/(name+str(long))
                folder.mkdir()
                J.O=L.O=folder
                # Restrict original row indices before halves_list, retaining D and its bins.
                arg=base
                J.indexes=within.indexes
                if long:
                    arg=(*base[:3],base[3][:,-1:],*base[4:6],['10long'])
                    idx=within.indexes(arg,model)
                    selected=idx[ms[idx]>10000]
                    J.indexes=lambda dataset,tag:selected
                J.job(arg,model,mode)
                for key in arg[-1]:
                    r=J.get(name+'_'+key)
                    assert not r['issues'] and not r['empty']
                    a,b=r['p']
                    i=int(a<.05)+2*int(b<.05)
                    assert r['shape']==['undetermined','rise_only','fall_only','rise_then_fall'][i]
                    row=dict(N=r['meta']['n'],beta_pp=[100*x for x in r['beta']],p_rise=a,p_fall=b,shape=labels[i],peak=r['peak'])
                    assert len(row['beta_pp'])==10 and row['beta_pp'][0]==0 and np.argmax(row['beta_pp'])+1==row['peak']
                    if key=='O1':
                        ref=L.read(FE/'results'/(name+'_O1.json'))
                        assert original[i]==ref['shape'] and row['N']==ref['meta']['n'] and row['peak']==ref['peak']
                        row['check']={}
                        for field in ['beta','p']:
                            diff=max(abs(np.array(r[field])-ref[field]))
                            row['check'][field]=float(diff)
                            np.testing.assert_allclose(r[field],ref[field],atol=1e-12,rtol=0)
                        print(name,row['check'],flush=True)
                    out[name+'_'+key]=row
                write(dest,json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False))
                gc.collect()
    assert len(out)==24
    scratch.cleanup()

if __name__=='__main__':
    calculate()

