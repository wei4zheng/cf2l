"""Estimate matched-sample models and bootstrap gain shares."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'run.py' and ('--help' in sys.argv or '-h' in sys.argv):
    print('Estimate matched-sample models and bootstrap gain shares.\nUsage: python run.py smoke | full')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
for _folder in ['cache', 'results', 'results_smoke', 'results_g', 'results_g_smoke']:
    (_module / _folder).mkdir(parents=True, exist_ok=True)
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from data import *
from scipy.sparse.csgraph import connected_components
from scipy.special import logit,expit
out={'decision':dict.fromkeys(['sample_gain','linear_share','bin_share','joint_share'],'not_run')}
def write(name,x):
    p=O/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,default=lambda a:a.tolist(),allow_nan=False),'utf8')
    tmp.replace(p)
def emit(stage):
    out['progress']=stage
    write('results.json',out)
    print(stage,round(time.time()-start,2),flush=True)
def sample(i):
    return dict(viewer=len(pd.unique(u[i])),video=len(pd.unique(v[i])),random=int((i<n).sum()),algorithm=int((i>=n).sum()),creator=len(pd.unique(au[i])))
uid,vid=[pd.factorize(t)[0].astype('i') for t in (u,v)]
def prune(i,f=None):
    if f is not None:i=i[f[au[i]]>0]
    while True:
        size=len(i)
        for ids in (uid,vid):
            a=ids[i]
            i=i[np.bincount(a,None if f is None else f[au[i]])[a]>1]
        if len(i)==size:return i
def indicator(a,d,w=None):
    return sparse.csr_matrix((np.ones(len(a)) if w is None else w,a,np.arange(len(a)+1,dtype='i')),shape=(len(a),d))
def design(i):
    ti,ps=D.parts[-1]
    assert D.meta['columns'][-3:]==['sin','cos','weekend']
    s=(i>=n).astype(float)
    return sparse.hstack([indicator(k[i],10,s)[:,1:],s[:,None],*[p[ti[i],None] for p in ps]],format='csr')
def absorb(i,X,f=None,scores=False):

    a,b=[pd.factorize(t[i])[0].astype('i') for t in (uid,vid)]
    w=np.ones(len(i)) if f is None else f[au[i]].astype(float)
    U=indicator(a,a.max()+1,w).T.tocsr()
    V=indicator(b,b.max()+1).T.tocsr()
    H=U@V.T
    T=H.T.tocsr()
    nu=np.bincount(a,w)[:,None]
    nv=np.bincount(b,w)[:,None]
    X=X.tocsr()
    X.eliminate_zeros()
    wx=X if f is None else X.multiply(w[:,None]).tocsr()
    gram=(X.T@wx).toarray()
    vs=(V@wx).toarray()
    us=(U@X).toarray()
    y=vs/nv
    rhs=us-H@y
    gram-=vs.T@y
    x=rhs/nu
    for step in range(2000):
        z=T@x/nv
        err=rhs+H@z-nu*x
        if np.max(abs(err/nu))<(1e-11 if scores or smoke else 1e-8):break
        x+=err/nu
    else:raise ArithmeticError('FE')

    gram-=(rhs+err).T@x
    gram=(gram+gram.T)/2
    if not scores:return gram
    nc=connected_components(sparse.bmat([[None,H],[T,None]],format='csr'),directed=False,return_labels=False)
    y-=z
    Z=X.toarray()
    for l in range(0,len(i),30000):
        j=slice(l,l+30000)
        Z[j]-=x[a[j]]+y[b[j]]
    return gram,Z,sum(H.shape)-nc
def fit(g,d,j):
    h=g[d,d]
    assert np.linalg.matrix_rank(h)==len(h)
    return np.linalg.solve(h,g[d,j])
def boxes(j):
    cuts=np.quantile(m[j],[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
    return cuts,np.searchsorted(cuts,m).astype('i')
def taste(j,t,box=None,f=None):
    cols=[indicator(k[j],10,t[j])]
    if box is not None:
        b=box[j]
        counts=np.bincount(k[j]*12+b,None if f is None else f[au[j]],minlength=120).reshape(10,12)
        cols.extend([indicator(k[j],10,e[j]),indicator(11*k[j]+np.maximum(b-1,0),110,(b>0).astype(float))])
    g=absorb(j,sparse.hstack(cols+[click[j,None]]),f)
    ans=dict(beta=100*fit(g,slice(10),-1))
    if box is not None:
        h=g[20:-1,20:-1]
        rank=np.linalg.matrix_rank(h)
        non=counts[:,1:].ravel()>0
        ans.update(jointbeta=100*fit(g,slice(20),-1).reshape(2,10),rank=rank,empty_bin=np.argwhere(counts==0)+1)
        if f is None:ans['bin_counts']=counts
        if not smoke and (rank!=non.sum() or (f is None and rank!=110) or np.any(counts[:,0]==0)):
            out['bins_stopped']=ans
            raise ArithmeticError('bin_rank '+str(rank)+'/110')
        theta=np.zeros((10,12))
        vals=np.zeros(110)
        ans["extra_rank_loss"]=int(non.sum()-rank)
        vals[non]=100*np.linalg.lstsq(h[non][:,non],g[20:-1,-1][non],rcond=None)[0]
        theta[:,1:]=vals.reshape(10,11)
        for l in range(1,12):
            missing=counts[:,l]==0
            theta[missing,l]=theta[missing,l-1]
        ans['theta']=theta
    return ans
def indices(i,t,a,box=None):
    q=k[i]
    cols=[t[i]*a['beta'][q]]
    if box is not None:
        l,r=a['jointbeta']
        cols.extend([a['theta'][q,box[i]],l[q]*t[i]+r[q]*e[i]])
    return cols
def gap(b):return np.array([b[4],b[4]-b[8]])
def levels(b):return b[9]+np.r_[0,b[4],b[8]]
def contrast(b,V,G,w):
    d=w@b
    se=np.sqrt(w@V@w)
    return dict(difference=d,se=se,t=d/se,p=stdtr(G-1,-d/se))
def clustered(i,Z,rank,g,j,mid=False):
    X=Z[:,:13]
    b=fit(g,slice(13),j)
    h=pd.factorize(au[i])[0]
    G=h.max()+1
    sc=indicator(h,G,Z[:,j]-X@b).T@X@np.linalg.inv(g[:13,:13])
    V=sc.T@sc*G/(G-1)*(len(i)-1)/(len(i)-rank-13)
    E=np.eye(13)
    w=E[3:6].mean(0) if mid else E[4]
    return dict(sample=sample(i),main_effect=b[9],interaction=np.r_[0,b[:9]],main_effectSE=np.sqrt(V[9,9]),interactionSE=np.r_[0,np.sqrt(V.diagonal()[:9])],contrast=[contrast(b,V,G,d) for d in [w,w-E[8]]])
def point(label,t):
    ok=np.isfinite(t)
    if label=='matched_M2':ok&=load('oldok')
    i=prune(i0[ok[i0]])
    j=prune(i[i<n])
    main=label=='unrestricted_M2'
    p=out[label]={}
    cols=[design(i),click[i,None]*100]
    if main:cols.append(t[i,None])
    names=['linear','binned','joint'] if main else ['linear']
    for key in (['S','A'] if label.endswith('M2') else ['S']):
        rows=j if key=='S' else prune(R[ok[R]])
        cut,box=boxes(rows) if main else (None,None)
        a=p[key]=dict(sample=sample(rows),**taste(rows,t,box))
        a['vs_fine_max_difference']=abs(a['beta']-ay[label]['L1']['beta']).max()
        if main:
            a['cutpoints']=cut
            for s,h in [('random',i[i<n]),('algorithm',i[i>=n])]:
                c=np.bincount(k[h]*12+box[h],minlength=120).reshape(10,12)
                a[s+'bin_fraction']=c/c.sum(1)[:,None]
                a[s+'top_three_bins']=a[s+'bin_fraction'][:,9:].sum(1)
        for val in indices(i,t,a,box):
            cols.extend([val[:,None],(click[i]*100-val)[:,None]])
        emit(label+key+' leverage')
    if 'A' in p:p['max_between_models']=abs(p['S']['beta']-p['A']['beta']).max()
    if label!='matched_M2':cols.append(indicator(k[i],10,t[i]))
    gram,Z,rank=absorb(i,sparse.hstack(cols),scores=True)
    p['gain']=clustered(i,Z,rank,gram,13)
    g=fit(gram,slice(13),13)
    if main:
        d=out['posthoc_accuracy']=clustered(i,Z,rank,gram,14,True)
        ref=ay[label]['L2']
        d.update(groups=d['main_effect']+d['interaction'],fine_raw=ref['delta'],fine_group_size=ref['N'],fine_contrast=ref['pair'])
        if not smoke:out['decision']['sample_gain']='sample_gain_rise_then_fall' if all(x['difference']>0 and x['p']<.025 for x in p['gain']['contrast']) else 'prerequisites_unmet'
    l=14+int(main)
    for key in ['S','A']:
        if key not in p:continue
        for name in names:
            h=fit(gram,slice(13),l)
            checkval=fit(gram,slice(13),l+1)
            ref=ay[label if name=='linear' else 'unrestricted_'+name]
            p[key][name]=dict(e0=h[9],e=np.r_[0,h[:9]],contrasts=gap(h),share=100*gap(h)/gap(g),level=100*levels(h)/levels(g),fine_share=ref['L3']['pct'],fine_random_count=ref['L1']['N'],max_identity_difference=abs(checkval-g+h).max())
            l+=2
    if label!='matched_M2':
        idx=np.r_[:13,l:l+10,13]
        gp=fit(gram[idx][:,idx],slice(23),-1)
        p['pooled']=dict(contrasts=gap(gp),reduction_share=100*(1-gap(gp)/gap(g)))
    emit(label+' estimate')
    return i,j

def logits():
    i=prune(R[load('oldok')[R]&np.isfinite(m[R])])
    assert np.isfinite(old[i]).all()
    path=W.parents[1]/'data/KuaiRand/Pure/KuaiRand-Pure/data/log_standard_4_08_to_4_21_pure.csv'
    raw=pd.read_csv(path,usecols=['tab','user_id','is_click'])
    q=raw[raw.tab==1].groupby('user_id').is_click.agg(['sum','size'])
    del raw
    st=load('stats')
    pure=((q['sum']+2)/(q['size']+10)).reindex(u[i]).to_numpy()
    full=(st[1,u[i]]+2)/(st[0,u[i]]+10)
    idx=vid[:n]
    Q=logit((np.bincount(idx,click[:n])[idx[i]]-click[i]+2)/(np.bincount(idx)[idx[i]]+9))
    days=pd.factorize(load('dates')[i],sort=True)[0]
    Z=indicator(k[i],10)
    g=pd.factorize(u[i])[0]
    G=g.max()+1
    d=out['posthoc_logit']=dict(sample=sample(i))
    for name,t in [('oldM',old),('M2',m)]:
        for src,A in [('Pure',pure),('27K',full)]:
            X=sparse.hstack([Z,Z.multiply(t[i,None]),np.c_[logit(A),Q],indicator(days,days.max()+1)[:,1:]],format='csr')
            assert np.isfinite(X.data).all()
            b=np.zeros(X.shape[1])
            for _ in range(100):
                p=expit(X@b)
                H=(X.T@X.multiply((p*(1-p))[:,None])).toarray()
                res=click[i]-p
                h=np.linalg.solve(H,X.T@res)
                if abs(h).max()<1e-10:break
                b+=h
            else:raise ArithmeticError('logit')
            sc=indicator(g,G,res).T@X@np.linalg.inv(H)[:,10:20]
            V=sc.T@sc*G/(G-1)*(len(i)-1)/(len(i)-len(b))
            E=np.eye(10)
            tests=[contrast(b[10:20],V,G,E[4:7].mean(0)-E[l]) for l in (0,9)]
            last=0
            for j,a in enumerate(sorted(tests,key=lambda x:x['p'])):
                last=a['Holm']=max(last,min(1.,(2-j)*a['p']))
            d[name+src]=dict(coefficient=b[10:20],SE=np.sqrt(V.diagonal()),contrast=tests)
    d['vs_fine_max_difference']=abs(d['M227K']['coefficient']-ay['matched_M2']['LL']['b']).max()
    emit('posthoc_logit')
def bootstrap(i,j):
    rng=np.random.default_rng(20271228)
    box=np.searchsorted(out['unrestricted_M2']['S']['cutpoints'],m).astype('i')
    draws=[]
    names=['linear','binned','joint']
    for l in range(300):
        f=np.bincount(rng.integers(B,size=B),minlength=B)
        r=prune(i[i<n],f)
        h=prune(i,f)
        a=taste(r,m,box,f)
        cols=[design(h),100*click[h,None]]+[x[:,None] for x in indices(h,m,a,box)]
        gram=absorb(h,sparse.hstack(cols),f)
        a["P2rank"]=np.linalg.matrix_rank(gram[:13,:13])
        coef=np.linalg.lstsq(gram[:13,:13],gram[:13,13:],rcond=None)[0] if smoke else fit(gram,slice(13),slice(13,None))
        def aslist(x):return np.r_[x[9],0,x[:9]]
        a.update(draw=l+1,random_count=f[au[r]].sum(),P2count=f[au[h]].sum(),g=aslist(coef[:,0]),e={name:aslist(x) for name,x in zip(names,coef[:,1:].T)})
        draws.append(a)
        if l==0 or (l+1)%10==0:
            write('sampling.json',draws)
            out['sampling']=dict(file='sampling.json',seed=20271228,creator_pool=B,repetitions=len(draws),P2rank_failures=sum(d["P2rank"]<13 for d in draws),extra_rank_failures=sum(d["extra_rank_loss"]>0 for d in draws),empty_bins=sum(bool(len(d['empty_bin'])) for d in draws))
            emit('sampling '+str(l+1))
    def gaps(x):
        a=np.array(x)
        return a[:,6,None]-a[:,[1,10]]
    gs=gaps([a['g'] for a in draws])
    for name,rule in zip(names,['linear_share','bin_share','joint_share']):
        es=gaps([a['e'][name] for a in draws])
        d=out['unrestricted_M2']['S'][name]
        ci=np.quantile(100*es/gs,[.025,.975],axis=0).T
        d.update(shareinterval=ci,einterval=np.quantile(es,[.025,.975],axis=0).T,estandard_error=es.std(0,ddof=1))
        if not smoke:
            ok=d['share'][0]>=30 and (ci[0,0]>0 or ci[0,1]<0)
            out['decision'][rule]=('met' if ok else 'not_met') if out['decision']['sample_gain']=='sample_gain_rise_then_fall' else 'no_decision'
def main():
    if not smoke:assert read(W/'results_g_smoke/results.json')['progress']=='complete'
    h=prune(i0)
    gram,Z,rank=absorb(h,sparse.hstack([design(h),click[h,None]*100]),scores=True)
    p=out['all_viewers']=clustered(h,Z,rank,gram,13)
    del Z
    p['deviation']=gap(fit(gram,slice(13),13))-[8.9746,5.2717]
    emit('all_viewers')
    i,j=point('unrestricted_M2',m)
    p=out['unrestricted_M2']
    for name in ['M1f','M3','E2','F']:point('unrestricted_'+name,load(name))
    point('matched_M2',m)
    logits()
    out['check']=dict(max_identity_difference=max(a['max_identity_difference'] for x in out.values() for key in ['S','A'] if key in x for a in x[key].values() if isinstance(a,dict) and 'max_identity_difference' in a),Avs_fine_difference=p['A']['vs_fine_max_difference'])
    if not smoke:
        for key,target in [('gain',[26119,5456,839291,205268]),('S',[26099,5443,839271,0]),('A',[26102,6751,1035230,0])]:
            out['check'][key+'sample_match']=list(p[key]['sample'].values())[:4]==target
    emit('check')
    bootstrap(i,j)
    emit('complete')
start=time.time()
try:main()
except Exception as ex:
    out['aborted']=repr(ex)
    emit('stopped')
    raise
