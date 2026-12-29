"""Learn viewer vectors with full start, then run full to estimate the score models."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'az.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Learn viewer vectors with full start, then run full to estimate the score models.\nUsage: python az.py smoke [test] | full [start]')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import os,sys,json,pickle,ctypes,traceback,time
from pathlib import Path
W=Path(__file__).resolve().parents[1]
C=W/'cache'
smoke=sys.argv[1]=='smoke'
assert sys.argv[1] in ['smoke','full']
O=W/('results_smoke' if smoke else 'results')
if smoke:C=C/'smoke'
C.mkdir(exist_ok=True)
for key in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS NUMBA_NUM_THREADS OMP_THREAD_LIMIT'.split():os.environ[key]='2'
os.environ['TMP']=os.environ['TEMP']=str(C)
def limit():
    from ctypes import wintypes as t
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateJobObjectW.restype=t.HANDLE
    job=t.HANDLE(k.CreateJobObjectW(None,None))
    buf=ctypes.create_string_buffer(144)
    ctypes.c_uint32.from_buffer(buf,16).value=256
    ctypes.c_size_t.from_buffer(buf,112).value=4900000000
    if not k.SetInformationJobObject(job,9,buf,144) or not k.AssignProcessToJobObject(job,t.HANDLE(-1)):raise ctypes.WinError(ctypes.get_last_error())
limit()
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
from scipy import sparse
from scipy.special import stdtr,expit,logit
from threadpoolctl import threadpool_limits
limits=threadpool_limits(2)
pa.set_cpu_count(2)
pa.set_io_thread_count(2)
P=W.parents[1]/'data/KuaiRand'
T=P/'27K/extracted/KuaiRand-27K/data'
Q=P/'Pure/KuaiRand-Pure/data'
AP=W.parent/'gain'
class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)
def prune(i,a,b):

    while True:
        count=len(i)
        for ids in (a,b):
            j=ids[i]
            i=i[np.bincount(j)[j]>1]
        if count==len(i):break
    return i,*(pd.factorize(ids[i])[0].astype("int32") for ids in (a,b))
def incidence(a):
    return sparse.csr_matrix((np.ones(len(a)),(a,np.arange(len(a),dtype='int32'))))
def project(z,a,b):

    U,V=incidence(a),incidence(b)
    cross=U@V.T
    back=cross.T.tocsr()
    nu,nv=np.diff(U.indptr)[:,None],np.diff(V.indptr)[:,None]
    us,vs=U@z,V@z
    x=us/nu
    for step in range(1,501):
        y=(vs-back@x)/nv
        change=(us-cross@y)/nu-x
        err=np.abs(change).max()
        if err<1e-8:break
        x+=change
    else:raise ArithmeticError(err)
    for l in range(0,len(a),50000):
        j=slice(l,l+50000)
        z[j]-=x[a[j]]+y[b[j]]
    return step,err,cross
from scipy.special import ndtr
from sklearn.utils.extmath import randomized_svd
AY=W.parent/'fine_taste/cache'
seed=20271227
rng=np.random.default_rng
files=sorted((AY/'base_rows').glob('*.parquet'))
out=O/'results.json'
res=json.loads(out.read_text('utf8')) if out.exists() else {'mode':sys.argv[1],'decision':dict.fromkeys('coverage_gate gain_gate score_signal iv_shape accuracy_shape iv_share bin_share'.split(),'not_run')}
def dump(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def write(p,s):
    t=p.with_suffix('.tmp')
    t.write_text(s,'utf8')
    t.replace(p)
def emit(stage):
    print(time.strftime('%H:%M:%S'),stage,flush=True)
    res['progress']=stage
    write(out,dump(res))
def learn():
    ids=np.unique(np.concatenate([np.unique(pq.read_table(f,columns=['user_id']).column(0).to_numpy()) for f in files]))
    if smoke:ids=np.sort(rng(seed).choice(ids,3000,False))
    U=int(ids.max())+1
    def stream():
        for f in files:
            t=pq.read_table(f,columns=['user_id','video_id','is_click','duration_ms'],use_threads=False).to_pandas()
            if smoke:t=t[t.user_id.isin(ids)]
            if len(t):yield (t.user_id.to_numpy().astype('i4'),t.video_id.to_numpy(),t.is_click.to_numpy(),t.duration_ms.to_numpy())
    counts=np.zeros(34000000,'i4')
    for u,v,y,d in stream():
        j=np.unique((u%512).astype('i8')*len(counts)+v)%len(counts)
        assert v.min()>=0 and v.max()<len(counts)
        np.add.at(counts,j,1)
    counts[:7583]=0
    sel=np.flatnonzero(counts>=50)
    sel=sel[np.argsort(-counts[sel],kind='stable')[:200000]]
    sel=rng(seed).permutation(sel)
    print('selected',len(sel))
    idx=np.full(len(counts),-1,'i4')
    idx[sel]=np.arange(len(sel))
    N=np.zeros(U,'i8')
    pool=[];blocks=[]
    for u,v,y,d in stream():
        b=np.searchsorted([8000,25000,63000,100000,169000],d,side='right')
        h=u%512
        n=np.bincount(h,minlength=512)
        N[np.unique(u)]=n[np.unique(h)]
        m=np.bincount(h,y,minlength=512)/np.maximum(1,n)
        nb=np.bincount(h*6+b,minlength=3072)
        mb=np.where(nb>=10,np.bincount(h*6+b,y,minlength=3072)/np.maximum(nb,1),np.repeat(m,6))
        w=v<7583
        pool.append(np.c_[u[w],v[w],y[w]])
        j=idx[v];w=j>=0
        a=sparse.coo_matrix(((y-mb[h*6+b])[w],(h[w],j[w])),shape=(512,len(sel))).tocsr()
        c=sparse.coo_matrix((np.ones(w.sum(),dtype='i4'),(h[w],j[w])),shape=a.shape).tocsr()
        a.data/=c.data
        blocks.append((int(u.min())//512,a))
    mat=sparse.vstack([a for _,a in blocks],format='csr')[:U]
    assert mat.shape[0]==U and (mat.getnnz(0)==counts[sel]).all()
    del blocks,counts,idx
    p=pd.DataFrame(np.vstack(pool),columns=['u','v','y']).groupby(['v','u'],as_index=False).y.max()
    np.save(C/'pool.npy',p.values)
    ok=N>=20
    result=res['taste']=dict(viewer=len(ids),exposures=N.sum(),video=len(sel),percentiles=[0,5,25,50,75,95,100],baseline_below20=len(ids)-ok.sum())
    zs=[]
    for name,sl in zip(['all','H1','H2'],[slice(None),slice(None,(len(sel)+1)//2),slice((len(sel)+1)//2,None)]):
        a=mat[:,sl].tocsr()
        du=np.diff(a.indptr);dj=a.getnnz(0)
        inv=1/np.sqrt(np.maximum(1,du))
        ok &= du>=20
        a.data*=np.repeat(inv,du)
        a.data/=np.sqrt(dj)[a.indices]
        print(name,a.shape,a.nnz,flush=True)
        l,s,r=sparse.linalg.svds(a,k=32,v0=np.ones(min(a.shape))/np.sqrt(min(a.shape)),tol=1e-6)
        sign=np.sign(r[np.arange(32),abs(r).argmax(1)])
        zs.append((l*(s*sign)*inv[:,None])[:,::-1])
        del r
        result[name]=dict(video=a.shape[1],observed_cells=a.nnz,nonzero=np.count_nonzero(a.data),s=s[::-1],D=np.percentile(du[ids],result['percentiles']))
        if name=='all':
            _,ss,rr=randomized_svd(a,32,n_iter=7,random_state=0)
            err=abs(ss[:5]/s[::-1][:5]-1)
            result['SVDcheck']=dict(s=ss[:5],relative_error=err,passed=bool(max(err)<.01))
            del rr,_
        emit('taste'+name)
    elig=np.flatnonzero(ok)
    g=rng(seed)
    x=g.integers(len(elig),size=20000);y=g.integers(len(elig)-1,size=20000);y+=y>=x
    def cos(z):
        a=z[elig];a/=np.linalg.norm(a,axis=1)[:,None]
        return (a[x]*a[y]).sum(1)
    result.update(available=len(elig),excluded=len(ids)-len(elig),cosine_correlation=np.corrcoef(*map(cos,zs[1:]))[0,1])
    np.savez(C/'taste.npz',z=zs,ok=ok,sel=sel,ids=ids)
    emit('tastes_ready')
if 'learn' in sys.argv:learn();sys.exit()
def load():
    global u,v,k,y,t,au,B,r,ok,Z,pool,both,valid,seen,vk
    with (W.parent/'fixed_effects/cache'/(O.name+'Pall.pkl')).open('rb') as f:D,u,v,Y,n,_,_=Loader(f).load()
    inputs,info=pd.read_pickle(AP/'cache'/f'inputs{smoke}.pkl')
    assert np.array_equal(Y[:,0],inputs['all'][0][:,0])
    del inputs
    u=u.astype('i4');v=v.astype('i4')
    y=Y[:,0].astype(float);k=D.bin.astype('i4')
    ti,parts=D.parts[-1]
    assert D.meta['columns'][-3:]==['sin','cos','weekend']
    t=np.column_stack([p[ti] for p in parts])
    au=np.unique(D.auth,return_inverse=True)[1].ravel().astype('i4');B=int(au.max())+1
    r=np.arange(len(u))<n
    start=n+info['all']['base_overlap_S']
    both=np.intersect1d(v[:n],v[start:])
    assert B==300 if smoke else len(both)==5465
    vk=np.zeros(7583,'i4');vk[v]=k
    data=np.load(C/'taste.npz')
    Z=data['z'];ok=np.zeros(max(32768,len(data['ok'])),bool);ok[:len(data['ok'])]=data['ok']
    valid=ok[u]&np.isin(v,both)&(r|(np.arange(len(u))>=start))
    pool=np.load(C/'pool.npy')
    pool=pool[ok[pool[:,1]]]
    seen=np.isin(u*7583+v,pool[:,1]*7583+pool[:,0])
def count(g):return np.bincount(g,minlength=10)
def sample(mode,m):
    p=pool if mode in ['third','fourth'] else pool[pool[:,2]>0]
    n=np.bincount(v[valid&r] if mode=='unrestricted_' else p[:,0],minlength=7583)
    vids=both[n[both]>=m]
    mask=valid&np.isin(v,vids)
    i=np.flatnonzero(mask&~seen)
    meta=dict(common_period=len(both),sample_threshold=m,coverage=len(vids),by_group=count(vk[vids]),excluded=(mask&seen).sum(),exposures=len(i),random=count(k[i[r[i]]]),algorithm=count(k[i[~r[i]]]),viewer=len(np.unique(u[i])),creator=len(np.unique(au[i])))
    print(mode,dump(meta))
    return vids,i,p,meta
if 'sample' in sys.argv:
    load()
    for m in [20,10]:sample('main',m)
    sys.exit()
def scores(mode,m,j,vids,i,p):
    gen=rng(seed+j)
    q=np.searchsorted(vids,v[i])
    users=u[i]
    a,b=np.searchsorted(p[:,0],vids),np.searchsorted(p[:,0],vids,'right')
    draws=np.array([gen.permutation(gen.choice(np.arange(x,h),m,False)) for x,h in zip(a,b)])
    who=p[draws,1];click=p[draws,2]
    prof=[];s=np.empty((len(i),3))
    for col,sl in enumerate([slice(None),slice(0,m//2),slice(m//2,None)]):
        z=Z[col]
        x=z[who[:,sl]]
        if mode=='third':
            w=click[:,sl];x*= (w-w.mean(1,keepdims=True))[:,:,None]
        c=x.mean(1);prof.append(c)
        c-=c.mean(0);z=z-z[ok[:len(z)]].mean(0)
        for l in range(0,len(i),30000):
            ix=slice(l,l+30000)
            s[ix,col]=np.einsum('ij,ij->i',z[users[ix]],c[q[ix]])
    sd=s[r[i]].std(0)
    s/=sd
    np.savez(C/f'{mode}{m}_{j}.npz',vids=vids,who=who,centered=prof,sd=sd,s=s,i=i)
    return s
def bins(s,random):
    return np.searchsorted(np.quantile(s[random,0],[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99]),s[:,0],side='right')
def design(g,alg,times):
    return np.column_stack([alg[:,None]*(g[:,None]==np.arange(1,10)),alg,times]).astype(float)
def box(g,h):
    return (g[:,None]*12+h[:,None]==(np.arange(10)[:,None]*12+np.arange(1,12)).ravel()).astype(float)
def diagnostic():
    load()
    res['coverage']={}
    for m in (20,10):
        vids,i,p,d=sample('main',m)
        s=scores('main',m,1,vids,i,p)
        h=bins(s,r[i])
        d['first_sd']=s[r[i]].std(0)
        for name,w in [('P2',np.arange(len(i))),('binned',np.flatnonzero(r[i]))]:
            l,a,b=prune(w,u[i],v[i])
            ix=i[l]
            x=design(k[ix],~r[ix],t[ix]) if name=='P2' else box(k[ix],h[l])
            d[name]=dict(after_pruning=len(ix),by_group=count(k[ix]),columns=x.shape[1],empty_column=int((np.abs(x).sum(0)==0).sum()))
            if len(ix):
                try:
                    project(x,a,b)
                    d[name]['rank']=np.linalg.matrix_rank(x,tol=1e-6)
                except ArithmeticError as err:d[name]['projection_error']=float(err.args[0])
        res['coverage'][str(m)]=d
        emit('smoke_design_check '+str(m))
    emit('smoke_only')
exec((W/'code/estimate.py').read_text('utf-8-sig'))
if 'test' in sys.argv:
    res['decision']=dict.fromkeys(res['decision'],'smoke_no_decision')
    res.pop('incomplete',None)
    res['simulation']=sim()
    emit('simulation_smoke')
    assert res['simulation']['passed']
elif smoke:learn();diagnostic()
elif 'start' in sys.argv:
    res={'mode':'full','decision':dict.fromkeys('coverage_gate gain_gate score_signal iv_shape accuracy_shape iv_share bin_share'.split(),'not_run')}
    emit('full_start')
    learn()
else:exec((W/'code/run.py').read_text('utf-8-sig'))
