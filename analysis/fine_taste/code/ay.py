"""Estimate taste fit from the complete baseline logs. Staged runs may use reuse after reconciliation."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'ay.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate taste fit from the complete baseline logs. Staged runs may use reuse after reconciliation.\nUsage: python ay.py {smoke,full} [gate | prep | points | boot | finish | roster]')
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
    ctypes.c_size_t.from_buffer(buf,112).value=5900000000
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
logs=[T/f'log_standard_4_08_to_4_21_27k_part{i}.csv' for i in (1,2)]
pure=Q/'log_standard_4_08_to_4_21_pure.csv'
cats=P/'kuairand_video_categories.csv'
feat=T/'video_features_basic_27k.csv'
au=W.parent/'scales/results/results.json'
files=[*logs,pure,cats,feat,au,AP/'cache/category.pkl',AP/'cache'/f'inputs{smoke}.pkl',W.parent/'fixed_effects/cache'/(O.name+'Pall.pkl'),Q/'log_random_4_22_to_5_08_pure.csv',Q/'log_standard_4_22_to_5_08_pure.csv']
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,x):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda t:t.tolist()),'utf8')
    tmp.replace(p)
res={'mode':sys.argv[1],'input_bytes':{str(p.relative_to(W.parents[1])):p.stat().st_size for p in files},'reconciliation':{},'decision':dict.fromkeys('fit_signal linear_shape logit_shape accuracy_shape linear_share bin_share joint_share'.split(),'not_run')}
def emit(stage):
    res['progress']=stage
    res['definition']={'matched_viewers':'Viewers retained after singleton removal in the original random sample.'}
    if smoke:
        res['input_bytes'].update({str(p.relative_to(W.parents[1])):p.stat().st_size for p in (AP/'results_smoke/results.json',AP/'cache2/smokemodels.json')})
    def clean(value):
        if isinstance(value,list):return [clean(v) for v in value]
        if not isinstance(value,dict):return value
        return {('total_n' if k=='n' and 'N' in value else k):clean(v) for k,v in value.items()}
    save(O/'results.json',clean(res))
    print(stage,flush=True)
def chunks(path,cols,**kw):
    types={c:('int8' if c in ('is_click','tab','is_rand') else 'int64' if c=='time_ms' else 'int32') for c in cols}
    return pd.read_csv(path,usecols=cols,dtype=types,chunksize=200000,**kw)
def base(cols):
    for path in logs[:1] if smoke else logs:
        yield from chunks(path,cols,nrows=5000000 if smoke else None)
def reconcile():
    keys=['user_id','video_id','time_ms']
    cols=keys+['tab']
    p=pd.concat(chunks(pure,keys),ignore_index=True)
    blocks=[]
    for q in (q for f in logs for q in chunks(f,cols)):
        blocks.append(q[q.video_id.isin(cat.index)].copy())
        last=int(q.user_id.iloc[-1])
    z=pd.concat(blocks,ignore_index=True)
    res['comparison_scope']='both_parts_full, smoke_first500ten_thousand_rows_incomplete_viewer'
    for q in [p,z]:q['rep']=q.groupby(keys).cumcount().astype('int32')
    hit=len(p.merge(z,on=keys+['rep']))
    g=res['reconciliation']
    g['index']=dict(total=len(p),hit=hit,ratio=hit/len(p),passed=hit/len(p)>=.99)
    emit('index')
    assert g['index']['passed']
    ids=nu.index
    ids=np.random.default_rng(20270803).choice(ids,1000,replace=False)
    z=z[(z.tab==1)&z.user_id.isin(ids)]
    ix=pd.MultiIndex.from_product([ids,cat.dropna().unique()])
    a=z.groupby(['user_id',z.video_id.map(cat)]).size().reindex(ix,fill_value=0)
    diff=(a.values!=nuc.reindex(ix,fill_value=0).values).reshape(1000,-1)
    g['first_level']=dict(users=1000,errors=diff.any(1).sum(),passed=not diff.any())
    emit('first_level')
    assert g['first_level']['passed']

class Design:pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if name=='Design':return Design
        return super().find_class(module,name)
def cap(i):
    return pd.DataFrame(dict(video_id=v[i],row=i)).sample(frac=1,random_state=20270401).groupby('video_id',sort=False).head(20).row.to_numpy()
def prune(i):
    a,b=D.parts[1][0],D.parts[0][0]
    while True:
        count=len(i)
        for ids in (a,b):
            j=ids[i]
            i=i[np.bincount(j)[j]>1]
        if count==len(i):break
    return i,*(pd.factorize(ids[i])[0].astype('int32') for ids in (a,b))
def taste(i):
    z=np.zeros((len(i),11))
    z[np.arange(len(i)),binid[i]]=M[i]
    z[:,10]=Y[i,0]
    return z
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
def pdesign(i,cols):
    ti,parts=D.parts[-1]
    assert D.meta['columns'][-3:]==['sin','cos','weekend']
    s=i>=n
    z=np.empty((len(i),13+len(cols)))
    for k in range(1,10):z[:,k-1]=s&(binid[i]==k)
    z[:,9]=s
    for j,p in enumerate(parts):z[:,10+j]=p[ti[i]]
    for j,c in enumerate(cols):z[:,13+j]=Y[i,c]
    return z
from scipy.sparse.csgraph import connected_components
E=np.eye(10)
names=['O1','G1','G3','G5']
def holm(items):
    last=0
    for j,t in enumerate(sorted(items,key=lambda a:a['p'])):
        last=max(last,min(1.,t['p']*(len(items)-j)))
        t.update(holm=last,passed=bool(last<.025 and t['diff']>0))
def test(b,V,G,w):
    diff=w@b
    se=np.sqrt(w@V@w)
    assert se>0
    return dict(diff=diff,se=se,t=diff/se,p=stdtr(G-1,-diff/se))
def pair(b,V,G):
    q=[test(b,V,G,E[4:7].mean(0)-E[k]) for k in [0,9]]
    holm(q)
    return q
def fit(z,k,c,rank):
    x=z[:,:k]
    y=z[:,k:]
    gram=x.T@x
    assert np.linalg.matrix_rank(gram)==k
    inv=np.linalg.inv(gram)
    coeff=inv@(x.T@y)
    H=incidence(c)
    G=H.shape[0]
    scale=G/(G-1)*(len(x)-1)/(len(x)-rank-k)
    for b,res in zip(coeff.T,(y-x@coeff).T):
        score=(H@(x*res[:,None]))@inv
        yield b*100,score.T@score*(10000*scale)

def gate():
    global D,u,v,n,Y,M,A,author,B,binid,R,S,both,den,level,cat,nu,nuc
    cat,nu,_,nuc,_=pd.read_pickle(files[6])
    if 'reuse' in sys.argv:
        res['reconciliation']=read(O/'results.json')['reconciliation']
        assert all(res['reconciliation'][j]['passed'] for j in ['index','first_level'])
    else:reconcile()
    with files[8].open('rb') as f:D,u,v,y,n,_,_=Loader(f).load()
    inputs,info=pd.read_pickle(files[7])
    Y,M=inputs['all']
    assert np.array_equal(Y[:,0],y[:,0])
    A,author=np.unique(D.auth,return_inverse=True)
    author=author.ravel().astype('int32')
    B=len(A)
    binid=D.bin
    R=np.arange(n,dtype='int32')
    S=np.arange(n+info['all']['base_overlap_S'],len(u),dtype='int32')
    both=np.intersect1d(v[R],v[S])
    assert B==300 if smoke else len(both)==5465
    i,a,b=prune(R[np.isfinite(M[R])])
    z=taste(i)
    project(z,a,b)
    x=z[:,:10].sum(1)
    pool=100*(x@z[:,10])/(x@x)
    global ap_users
    ap_users=np.unique(u[i])
    if not smoke:assert len(ap_users)==13700
    N=len(i)
    i,a,b=prune(np.r_[R[np.isin(v[R],both)],S])
    z=pdesign(i,[0])
    project(z,a,b)
    x=z[:,:13]
    den=np.r_[0,np.linalg.solve(x.T@x,x.T@z[:,13])[:9]*100]
    ref=[8.46,8.97] if not smoke else [read(AP/'results_smoke/results.json')['L1']['pool'],read(AP/'cache2/smokemodels.json')['all']['results']['O1']['beta'][5]]
    ok=np.all(abs(np.array([pool,den[5]])-ref)<.01)
    res['reconciliation']['replication']=dict(pool=pool,N=N,gain=den,N_gain=len(i),ref=ref,passed=ok)
    emit('replication')
    assert ok
    level=np.array(read(au)['GS']['b'][0])
    assert np.array_equal(level[[0,5,9]].round(2),[19.16,31.93,24.76])
    res['scales']=dict(level=level,N=read(au)['GS']['nv'])
    emit('reconciled')
def run():
    try:
        gate()
        main()
    except Exception:
        res['aborted']={'error':traceback.format_exc()}
        emit('stopped')
        raise
if sys.argv[-1]=='gate':
    def main():pass
    run()
    sys.exit(0)

def makebase():
    folder=C/'base_rows'
    folder.mkdir(exist_ok=True)
    cols='user_id video_id is_click duration_ms date'.split()
    writers={}
    count=0
    maxima=np.zeros(5,dtype='int64')
    minima=maxima+2**31
    try:
        for q in base(cols+['tab']):
            q=q.loc[q.tab==1,cols]
            if not len(q):continue
            maxima=np.maximum(maxima,q.max().values)
            minima=np.minimum(minima,q.min().values)
            count+=len(q)
            assert q.user_id.between(0,32767).all()
            q.user_id=q.user_id.astype('int16')
            for j,t in q.groupby(q.user_id//512):
                table=pa.Table.from_pandas(t,preserve_index=False)
                if j not in writers:writers[j]=pq.ParquetWriter(folder/f'u{j:03}.parquet',table.schema,compression='zstd')
                writers[j].write_table(table)
    finally:
        for wr in writers.values():wr.close()
    paths=sorted(folder.glob('u*.parquet'))
    assert len(paths)==len(writers) and sum(pq.ParquetFile(p).metadata.num_rows for p in paths)==count
    res['base_table']=dict(rows=count,parts=len(paths),min=minima,max=maxima)
    emit('base_table')
def pieces(cols=None):
    for path in sorted((C/'base_rows').glob('*.parquet')):
        for block in pq.ParquetFile(path).iter_batches(batch_size=200000,columns=cols,use_threads=False):
            yield block.to_pandas()
def codes():
    cols=['final_video_id']+[s+'_level_category_id' for s in ['first','second','third']]
    raw=np.full((3,34000000),-124,dtype='int32')
    for q in pd.read_csv(cats,usecols=cols,chunksize=200000,dtype={cols[0]:'int32',**{s:'float32' for s in cols[1:]}}):
        ix=q[cols[0]].values
        assert ix.min()>=0
        raw[:,ix]=q[cols[1:]].fillna(-124).to_numpy('int32').T

    for j in range(3):
        a=raw[j]
        index={}
        for start in range(0,len(a),200000):
            sl=slice(start,start+200000)
            val=a[sl]
            parent=raw[j-1,sl] if j else np.full(len(val),-1)
            unknown=val==-124
            key=np.where(unknown,-parent-2,val)
            keys,inv=np.unique(key,return_inverse=True)
            val[:]=np.array([-1 if x==-1 else index.setdefault(int(x),len(index)) for x in keys],dtype='int32')[inv.ravel()]
    assert np.all((raw[:,v].max(axis=1))<32767)
    assert raw.max()<32767
    np.save(C/'secondary_video.npy',raw[1].astype('int16'))
    return raw.astype('int16')


def prepare():
    global Z,stats,dates,oldok,capidx,lookup,counts
    lookup=codes()
    assert lookup.max()<32767
    aid=np.full(lookup.shape[1],-1,dtype='int16')
    for q in chunks(feat,['video_id','author_id']):
        t=q[q.author_id.isin(A)]
        aid[t.video_id.values]=pd.Index(A).get_indexer(t.author_id)
    assert np.array_equal(aid[v],author)
    L=32768
    stats=np.zeros((6,L),dtype='int32')
    counts=[np.zeros((L,int(c.max())+1),dtype='int32') for c in lookup]
    stays=np.zeros_like(counts[1])
    keys=np.unique(u.astype('int64')*B+author)
    ac=np.zeros(len(keys),dtype='int32')
    vids=np.unique(v)
    vk=np.unique(u.astype('int64')*8000+v)
    vc=np.zeros(len(vk),dtype='int32')
    assert vids.max()<8000
    exp=np.zeros(8000,dtype='int32')
    people=np.zeros(8000,dtype='int32')
    def update(target,table,query):
        j=np.minimum(np.searchsorted(table,query),len(table)-1)
        np.add.at(target,j[table[j]==query],1)
    for q in pieces():
        h,w,y,d=[q[c].to_numpy('int32') for c in ['user_id','video_id','is_click','duration_ms']]
        for j,t in enumerate([np.ones(len(h),bool),d>=100000,d<=41000]):
            stats[j*2]+=np.bincount(h[t],minlength=L).astype('int32')
            stats[j*2+1]+=np.bincount(h[t],y[t],minlength=L).astype('int32')
        for j,c in enumerate(lookup):
            cc=c[w]
            t=cc>=0
            np.add.at(counts[j],(h[t],cc[t]),1)
            if j==1:np.add.at(stays,(h[t],cc[t]),y[t])
        t=aid[w]>=0
        update(ac,keys,h[t]*B+aid[w[t]])
        t=w<8000
        update(vc,vk,h[t]*8000+w[t])
    for path in sorted((C/'base_rows').glob('*.parquet')):
        pairs=[]
        for batch in pq.ParquetFile(path).iter_batches(columns=['user_id','video_id']):
            q=batch.to_pandas()
            q=q[(stats[0,q.user_id]>=20)&q.video_id.isin(both)]
            np.add.at(exp,q.video_id.values,1)
            pairs.append(q.drop_duplicates())
        np.add.at(people,pd.concat(pairs).drop_duplicates().video_id.values,1)
    group=np.zeros(8000,dtype='int32')
    group[v]=binid+1
    df=pd.DataFrame(dict(video_id=both,G=group[both],exposures=exp[both],viewer=people[both]))
    df.to_csv(C/'baseline_exposures_per_video.csv',index=False,encoding='utf-8-sig')
    tab={}
    for j,t in df.groupby('G'):
        x=t.viewer
        tab[int(j)]={'videos':len(x),**{f'p{p}':x.quantile(p/100) for p in [10,25,50,75,90]},**{f'at_least{p}proportion':(x>=p).mean() for p in [10,20,40,60,100]}}
    pd.DataFrame.from_dict(tab,orient='index').to_csv(C/'baseline_exposures_by_duration.csv',index_label='G',encoding='utf-8-sig')
    res['exposure_count']=tab


    N=stats[0,u].astype(float)
    oldok=np.isin(u,ap_users)
    valid=N>=20
    Z={}
    desc=res['description']={}
    def record(key,x):
        ok=valid&np.isfinite(x)
        r=R[ok[R]]
        s=S[ok[S]]
        ref=np.sort(x[r])
        z=np.full(len(u),np.nan)
        z[ok]=(ref.searchsorted(x[ok])+ref.searchsorted(x[ok],'right'))/(2*len(ref))
        Z[key]=z
        common=r[np.isfinite(M[r])]
        desc[key]=dict(users=len(np.unique(u[ok])),random_users=len(np.unique(u[r])),R=len(r),S=len(s),common=len(common),corr=np.corrcoef(z[common],M[common])[0,1])
        if key.startswith('F'):desc[key].update(Rpositive=(x[r]>0).mean(),Spositive=(x[s]>0).mean())
    with np.errstate(divide='ignore',invalid='ignore'):
        for j,key in enumerate(['M1f','M2','M3']):
            cc=lookup[j,v]
            pc=counts[j].sum(0)[cc]/stats[0].sum()
            nc=counts[j][u,cc]
            record(key,np.where(cc<0,np.nan,np.log((nc+10*pc)/(N+10))-np.log(pc)))
            if j==1:
                rate=stats[1,u]/N
                record('E2',np.where(cc<0,np.nan,(stays[u,cc]+10*rate)/(nc+10)-rate))
    a=ac[np.searchsorted(keys,u.astype('int64')*B+author)]
    b=vc[np.searchsorted(vk,u.astype('int64')*8000+v)]
    assert (a>=b).all()
    record('F',np.log1p(a.astype(float)))
    record('Fexcluded',np.log1p((a-b).astype(float)))
    users=np.unique(u)
    h=stats[0,users]
    desc['baseline']=dict(users=len(h),removed=(h<20).sum(),classes=[np.count_nonzero(c.sum(0)) for c in counts],p=[5,25,50,75,95],all=np.percentile(h,[5,25,50,75,95]),eligible=np.percentile(h[h>=20],[5,25,50,75,95]))
    capidx=np.r_[cap(R),cap(S)]
    dates=[]
    start=0
    for path in [files[9],pure,files[10]]:
        for q in chunks(path,['tab','user_id','video_id','date','is_click']):
            q=q[(q.tab==1)&q.video_id.isin(vids)]
            t=slice(start,start+len(q))
            assert np.array_equal(u[t],q.user_id) and np.array_equal(v[t],q.video_id) and np.array_equal(Y[t,0],q.is_click)
            dates.append(q.date.values)
            start+=len(q)
    dates=np.concatenate(dates)
    assert np.array_equal((dates>=20220422)&(dates<=20220508),(np.arange(len(u))<n)|(np.arange(len(u))>=S[0]))
    for key,x in dict(**Z,stats=stats,dates=dates,oldok=oldok,capidx=capidx,second=counts[1]).items():np.save(C/(key+'.npy'),x)
    emit('summary')
if sys.argv[-1]=='prep':
    def main():
        makebase()
        prepare()
    run()
    sys.exit(0)

def llfit(X,i,logistic):
    k=binid
    t=Y[i,0].astype(float)
    b=np.zeros(X.shape[1])
    for step in range(100):
        p=expit(X@b) if logistic else X@b
        w=p*(1-p) if logistic else np.ones(len(i))
        H=(X.T@X.multiply(w[:,None])).toarray()
        delta=np.linalg.solve(H,X.T@(t-p))
        if abs(delta).max()<1e-10:break
        b+=delta
    else:raise ArithmeticError('regression_failed')
    g=pd.factorize(u[i])[0]
    G=g.max()+1
    score=sparse.csr_matrix((t-p,(g,np.arange(len(i)))))@X
    J=np.linalg.inv(H)[:,10:20]
    influence=score@J
    V=influence.T@influence*G/(G-1)*(len(i)-1)/(len(i)-len(b))
    B=b[10:20]
    if not logistic:B,V=B*100,V*10000
    res=dict(b=B,se=np.sqrt(V.diagonal()),cov=V,tests=pair(B,V,G),iterations=step+1)
    if logistic:res['ame']=100*B*np.bincount(k[i],w)/np.bincount(k[i])
    return res
def models(i,m):
    k=binid
    y=Y[:,0].astype(float)
    A=logit((stats[1,u[i]]+2)/(stats[0,u[i]]+10))
    idx=pd.factorize(v[:n])[0]
    Q=logit((np.bincount(idx,y[:n])[idx[i]]-y[i]+2)/(np.bincount(idx)[idx[i]]-1+10))
    def indicators(ids):return sparse.csr_matrix((np.ones(len(i)),(np.arange(len(i)),ids)))
    B=indicators(k[i].astype(int))
    days=indicators(np.unique(dates[i],return_inverse=True)[1].ravel())
    X=sparse.hstack([B,B.multiply(m[:,None]),np.column_stack([A,Q]),days[:,1:]],format='csr')
    assert np.isfinite(X.data).all()
    return {name:llfit(X,i,name=='LL') for name in ['LL']}

def delta(c,t):
    N=c.sum(0)
    G=np.count_nonzero(c.sum(1))
    avg=t.sum(0)/N
    sc=(t-c*avg)/N
    s=sc[:,10:]-sc[:,:10]
    V=s.T@s*(G/(G-1)*(N.sum()-1)/(N.sum()-20))
    d=avg[10:]-avg[:10]
    return dict(N=N,n=N.sum(),G=G,R=avg[:10],S=avg[10:],delta=d,se=np.sqrt(V.diagonal()),pair=pair(d,V,G))
def bucket(m):
    return np.minimum((10*m).astype('int32'),9)
def cell(m,boxes=False):
    i=capidx[np.isfinite(m[capidx])]
    j=author[i]*20+binid[i]+10*(i>=n)
    c=np.bincount(j,minlength=B*20).reshape(B,20)
    if boxes:return c,np.bincount(j*10+bucket(m[i]),minlength=B*200).reshape(B,200)
    return c,np.bincount(j,m[i],minlength=B*20).reshape(B,20)
def gaps(t):return t[...,5,None]-t[...,[0,9]]
def dec(x):
    return dict(explained=x,gap=gaps(x),actual=gaps(den),pct=gaps(x)*100/gaps(den))
def mat(i,ms,box=False):
    k=binid[i].astype('int32')
    j=np.arange(len(i))
    z=np.zeros((len(i),10*len(ms)+90*box+1))
    for l,m in enumerate(ms):z[j,10*l+k]=m[i]
    if box:
        b=bucket(Z['M2'][i])
        t=b>0
        z[j[t],10*len(ms)+9*k[t]+b[t]-1]=1
    z[:,-1]=Y[i,0]
    return z
def regress(i,ms,box=False,alg=False,p=None):
    rows,a,b=prune(i)
    z=mat(rows,ms,box)
    if alg:z=np.column_stack((ms[0][rows],Y[rows,0]))
    if p is not None:z=np.column_stack((np.eye(10)[binid[rows],1:]*p[rows,None],z))
    step,err,graph=project(z,a,b)
    nc=connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
    rank=sum(graph.shape)-nc
    G=graph.shape[0]
    beta,V=next(fit(z,z.shape[1]-1,a,rank))
    out=dict(N=len(rows),G=G,videos=graph.shape[1],groupN=np.bincount(binid[rows]),beta=beta,se=np.sqrt(V.diagonal()))
    if len(ms)==1 and not alg and p is None:
        bp,vp=next(fit(np.column_stack((z[:,:10].sum(1),z[:,10])),1,a,rank))
        out.update(pool=bp[0],t=bp[0]/np.sqrt(vp[0,0]),pair=pair(beta,V,G))
    return rows,out,V
def shape(q):
    return ['no_duration_pattern','rise_only','fall_only','rise_then_fall'][int(q[0]['passed'])+2*int(q[1]['passed'])]


def point(label,name):
    m=Z[name] if label=='unrestricted_' else np.where(oldok,Z[name],np.nan)
    r=R[np.isfinite(m[R])]
    s=S[np.isfinite(m[S])]
    i,o,V=regress(r,[m])
    o.update(users=len(np.unique(u[np.r_[r,s]])),random_users=len(np.unique(u[r])),R=len(r),S=len(s))
    d=delta(*cell(m))
    out=res[label+name]=dict(L1=o,L2=d,L3=dec(o['beta']*d['delta']))
    if name=='M2':
        out.update(models(i,m[i]))
        out['LL'].update(N=len(i),G=o['G'])
        avg=100*np.bincount(binid[i],Y[i,0])/o['groupN']
        o.update(rate=avg,relative=o['beta']/avg)
        if label=='unrestricted_':
            out['L3']['level_pct']=100*out['L3']['explained']/level
            if not smoke:
                rules=res['decision']
                if o['t']>5:
                    rules.update(fit_signal='informative',linear_shape=shape(o['pair']),logit_shape=shape(out['LL']['tests']),accuracy_shape=shape(d['pair']))
                else:
                    rules.update(dict.fromkeys(rules,'undetermined'))
                    rules.update(fit_signal='failed')
            emit('M2unrestricted_estimates')
            _,h,_=regress(r,[],True)
            c,t=cell(m,True)
            frac=t.sum(0).reshape(20,10)/c.sum(0)[:,None]
            val=((frac[10:,1:]-frac[:10,1:])*h['beta'].reshape(10,9)).sum(1)
            res['unrestricted_binned']=dict(L1=h,L2=dict(N=c.sum(0),a=frac[10:],r=frac[:10],top=frac[10:,9]),L3=dict(**dec(val),level_pct=100*val/level))
            joint(['M2','E2'])
            emit('binned_and_joint_estimates')
    _,a,_=regress(s,[m],alg=True)
    out['algorithm']=dict(**a,t=a['beta'][0]/a['se'][0])
def joint(names):
    ms=[Z[key] for key in names]
    ok=np.logical_and.reduce([np.isfinite(m) for m in ms])
    _,h,_=regress(R[ok[R]],ms)
    ds=[delta(*cell(np.where(ok,m,np.nan))) for m in ms]
    val=(np.array([d['delta'] for d in ds])*h['beta'].reshape(-1,10)).sum(0)
    res['unrestricted_joint' if len(ms)==2 else 'unrestricted_joint_plusF']=dict(L1=h,L2=ds,L3=dec(val))
def points():
    for name in ['M2','M1f','M3','E2','F','Fexcluded']:
        for label in ['unrestricted_','matched_']:
            point(label,name)
            emit(label+name)
    joint(['M2','E2','F'])
    emit('other_estimates')
def restore():
    global stats,dates,capidx,oldok,Z
    def load(k):return np.load(C/(k+'.npy'))
    stats,dates,capidx=map(load,['stats','dates','capidx'])
    oldok=np.isin(u,ap_users)
    Z={k:load(k) for k in ['M2','E2','M1f','M3','F','Fexcluded']}
if sys.argv[-1]=='points':
    res.update(read(O/'results.json'))
    def main():
        restore()
        points()
    run()
    sys.exit(0)


def boot():
    m,e=Z['M2'],Z['E2']
    assert np.array_equal(np.isfinite(m),np.isfinite(e))
    r=R[np.isfinite(m[R])]
    c,t=cell(m)
    _,w=cell(e)
    _,h=cell(m,True)
    rng=np.random.default_rng(20270803)
    draws=[]
    start=time.time()
    for j in range(300):
        freq=np.bincount(rng.integers(B,size=B),minlength=B)
        i,a,b=prune(np.repeat(r,freq[author[r]]))
        z=mat(i,[m,e],True)
        step,err,_=project(z,a,b)
        def slopes(x):
            gram=x.T@x
            rank=np.linalg.matrix_rank(gram)
            if rank!=len(gram):raise ArithmeticError(f'number{j+1}samples, {len(gram)}column_rank{rank}')
            return np.linalg.solve(gram,x.T@z[:,-1])*100
        l=slopes(z[:,:10])
        ab=slopes(z[:,:20]).reshape(2,10)
        theta=slopes(z[:,20:-1]).reshape(10,9)
        N=freq@c
        assert N.min()>0
        means=np.array([freq@t,freq@w])/N
        d=means[:,10:]-means[:,:10]
        share=(freq@h).reshape(20,10)/N[:,None]
        draws.append(dict(N=len(i),cap=N.sum(),step=step,err=err,linear=l*d[0],joint=(ab*d).sum(0),box=(theta*(share[10:,1:]-share[:10,1:])).sum(1)))
        del z
        if j==0 or (j+1)%25==0:
            save(C/'draws.json',draws)
            print(j+1,time.time()-start,flush=True)
    for key,which,rule in [('unrestricted_M2','linear','linear_share'),('unrestricted_binned','box','bin_share'),('unrestricted_joint','joint','joint_share')]:
        z=res[key]['L3']
        vals=np.array([d[which] for d in draws])
        ci=np.percentile(gaps(vals)*100/gaps(den),[2.5,97.5],axis=0).T
        z.update(interval=ci,draws=300,ci=np.percentile(vals,[2.5,97.5],axis=0).T)
        if not smoke and res['decision']['fit_signal']=='informative':
            res['decision'][rule]='met' if z['pct'][0]>=30 and np.prod(ci[0])>0 else 'not_met'
    emit('three_intervals')
if sys.argv[-1]=='boot':
    res.update(read(O/'results.json'))
    def main():
        restore()
        boot()
    run()
    sys.exit(0)


def tolerance():
    n0,y0,nl,yl,ns,ys=stats
    h=np.flatnonzero((nl>=20)&(ns>=20))
    avg=y0[h]/n0[h]
    val=(yl[h]+10*avg)/(nl[h]+10)-(ys[h]+10*avg)/(ns[h]+10)
    p=np.full(len(n0),np.nan)
    p[h]=(pd.Series(val).rank().values-.5)/len(h)
    p=p[u]
    r=R[np.isfinite(p[R])]
    _,o,V=regress(r,[],p=p)
    w=np.arange(10)-4.5
    o.update(eligible=len(h),trend=test(o['beta'],V,o['G'],w[1:]/(w@w)),gamma10=o['beta'][-1])
    m=Z['M2']
    r=r[np.isfinite(m[r])]
    _,a,V=regress(r,[m],p=p)
    _,base,_=regress(r,[m])
    beta=a['beta'][9:]
    q=pair(beta,V[9:,9:],a['G'])
    a.update(M2=beta,pair=q)
    for label,ref in [('same_sample',base),('original_unrestricted',res['unrestricted_M2']['L1'])]:
        a[label]=dict(N=ref['N'],change=beta-ref['beta'],pair_change=[x['diff']-y['diff'] for x,y in zip(q,ref['pair'])])
    res['time_cost']=dict(P1=o,plusM2=a)
    emit('time_cost')


def finish():
    tolerance()
    emit('complete')
def main():
    if sys.argv[-1]=='roster':
        restore()
        np.save(C/'oldok.npy',oldok)
        for name in ['M2','M1f','M3','E2','F','Fexcluded']:
            point('matched_',name)
        assert res['matched_M2']['L1']['users']<=len(ap_users)
        if not smoke:assert res['matched_M2']['L1']['users']==13700
        emit('complete')
        return
    if sys.argv[-1]=='finish':
        restore()
        if not (C/'secondary_video.npy').exists():codes()
    else:
        makebase()
        prepare()
        points()
        boot()
    finish()
if sys.argv[-1] in ('finish','roster'):
    res.update(read(O/'results.json'))
    if sys.argv[-1]=='roster':assert res['progress']=='complete'
if not smoke:assert read(W/'results_smoke/results.json')['progress']=='complete'
run()
