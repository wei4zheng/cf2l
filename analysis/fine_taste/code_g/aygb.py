"""Estimate original fit on matched samples. Use --replace to regenerate the bundled summary."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'aygb.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate original fit on matched samples. Use --replace to regenerate the bundled summary.\nUsage: python aygb.py full [--replace]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_g', 'results_g_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import sys,ast
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder))
from data import *
from scipy.sparse.csgraph import connected_components

src=folder/'run.py'
tree=ast.parse(src.read_text('utf-8-sig'))
names='sample prune indicator design absorb fit boxes gap levels contrast clustered'.split()
tree.body=[x for x in tree.body if (isinstance(x,ast.FunctionDef) and x.name in names)
           or (isinstance(x,ast.Assign) and ast.unparse(x.targets[0])=='(uid, vid)')]
exec(compile(tree,str(src),'exec'))
assert not smoke
m=old
ref=read(O/'results.json')['matched_M2']
ap=read(W.parent/'gain/results2/results.json')
out=dict(details='Post hoc comparison excluded from decisions.',seed=20271228,creator_pool=B,
         comparison={'old M original_specification(original)':ap['L3']['common_period']['pct'],'M2 matched_original(fine)':ay['matched_M2']['L3']['pct'],
             **{'M2 matched_same '+s+'(matched_model)':ref[s]['linear']['share'] for s in 'SA'}},sampling=[])
def save(stage):
    out['progress']=stage
    path=C/('matched_'+str(os.getpid())+'.json')
    with path.open('x',encoding='utf8') as f:
        json.dump(out,f,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False)
    path.replace(O/'original_matched.json')
    print(stage,time.strftime('%H:%M:%S'),flush=True)
def estimate(j,box,f=None):
    b=box[j]
    counts=np.bincount(k[j]*12+b,None if f is None else f[au[j]],minlength=120).reshape(10,12)
    X=sparse.hstack([indicator(k[j],10,m[j]),indicator(11*k[j]+np.maximum(b-1,0),110,(b>0).astype(float)),click[j,None]])
    G=absorb(j,X,f)
    h=G[10:-1,10:-1]
    rank=np.linalg.matrix_rank(h)
    mask=counts[:,1:].ravel()>0
    res=dict(beta=100*fit(G,slice(10),-1),rank=rank,empty_bin=np.argwhere(counts==0)+1)
    if f is None:
        res.update(sample=sample(j),bin_counts=counts,pooled=100*G[:10,-1].sum()/G[:10,:10].sum())
    if rank!=mask.sum() or (f is None and rank!=110) or np.any(counts[:,0]==0):
        out['estimate_at_stop']=res
        raise ArithmeticError(f'bin_rank {rank}/110')
    t=np.zeros((10,12))
    t[:,1:]=np.bincount(np.flatnonzero(mask),100*np.linalg.lstsq(h[mask][:,mask],G[10:-1,-1][mask],rcond=None)[0],minlength=110).reshape(10,11)
    for l in range(1,12):
        miss=counts[:,l]==0
        t[miss,l]=t[miss,l-1]
    res['theta']=t
    return res
def idx(i,a,b):
    return [m[i]*a['beta'][k[i]],a['theta'][k[i],b[i]]]
def vec(x):return np.r_[x[9],0,x[:9]]
types=['linear','binned']
def main():
    ok=load('oldok')
    i=prune(i0[(ok & np.isfinite(load('M2')))[i0]])
    assert np.isfinite(m[i]).all() and sample(i)==ref['gain']['sample']
    assert np.array_equal(i,prune(i0[(ok & np.isfinite(m))[i0]]))
    cols=[design(i),100*click[i,None],m[i,None]]
    for s,j in [('A',prune(R[np.isfinite(m[R])])),('S',prune(i[i<n]))]:
        assert np.isfinite(m[j]).all() and sample(j)==ref[s]['sample']
        if s=='A':assert ok[j].all()
        cut,box=boxes(j)
        a=out[s]=estimate(j,box)
        a['cutpoints']=cut
        if s=='A':
            err=abs(a['beta']-[7.56,8.33,9.25,10.50,8.61,9.21,9.26,8.09,7.69,6.02]).max()
            out['original_check']=dict(ten_group_max_difference=err,pooled_difference=abs(a['pooled']-8.4567),unrounded_max_difference=abs(a['beta']-ap['L1']['beta']).max(),unrounded_pooled_difference=abs(a['pooled']-ap['L1']['pool']))
            if max(out['original_check'].values())>.01:raise ArithmeticError('original_differenceexceeds0.01')
        for tag,h in [('random',i[i<n]),('algorithm',i[i>=n])]:
            c=np.bincount(k[h]*12+box[h],minlength=120).reshape(10,12)
            a[tag+'top_three_bins']=c[:,9:].sum(1)/c.sum(1)
        for x in idx(i,a,box):cols.extend([x[:,None],(100*click[i]-x)[:,None]])
        save(s+' leverage')
    G,Z,rk=absorb(i,sparse.hstack(cols),scores=True)
    d=out['accuracy']=clustered(i,Z,rk,G,14,True)
    d['groups']=d['main_effect']+d['interaction']
    q=out['gain']=clustered(i,Z,rk,G,13)
    del Z,cols
    g=fit(G,slice(13),13)
    q['contrasts']=gap(g)
    q['contrast_difference']=gap(g)-[x['difference'] for x in ref['gain']['contrast']]
    q['max_difference']=abs(vec(g)-np.r_[ref['gain']['main_effect'],ref['gain']['interaction']]).max()
    l=15
    for s in 'AS':
        for name in types:
            h=fit(G,slice(13),l)
            z=fit(G,slice(13),l+1)
            out[s][name]=dict(e=vec(h),contrasts=gap(h),share=100*gap(h)/gap(g),level=100*levels(h)/levels(g),max_identity_difference=abs(z-g+h).max())
            l+=2
    save('estimate')
    rng=np.random.default_rng(20271228)
    draws=out['sampling']
    for l in range(300):
        f=np.bincount(rng.integers(B,size=B),minlength=B)
        j=prune(i[i<n],f)
        h=prune(i,f)
        a=estimate(j,box,f)
        G=absorb(h,sparse.hstack([design(h),100*click[h,None]]+[x[:,None] for x in idx(h,a,box)]),f)
        co=fit(G,slice(13),slice(13,None))
        a.update(draw=l+1,random_count=f[au[j]].sum(),P2count=f[au[h]].sum(),g=vec(co[:,0]),e={name:vec(x) for name,x in zip(types,co[:,1:].T)})
        draws.append(a)
        if l==0 or (l+1)%20==0:save('sampling '+str(l+1))
    def diff(x):
        b=np.array(x)
        return b[:,6,None]-b[:,[1,10]]
    gs=diff([a['g'] for a in draws])
    for name in types:
        es=diff([a['e'][name] for a in draws])
        out['S'][name].update(shareinterval=np.quantile(100*es/gs,[.025,.975],axis=0).T,einterval=np.quantile(es,[.025,.975],axis=0).T,estandard_error=es.std(0,ddof=1))
    out['empty_bins']=sum(len(a['empty_bin'])>0 for a in draws)
    save('complete')
if '--replace' not in sys.argv and (O/'original_matched.json').exists() and read(O/'original_matched.json').get('stop_reason')!='AssertionError()':raise FileExistsError
try:main()
except Exception as ex:
    out['stop_reason']=repr(ex)
    save('stopped')
    raise
