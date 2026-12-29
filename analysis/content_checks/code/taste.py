import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python taste.py    Fit taste models and marginal effects.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import *
from scipy.special import expit,logit
def random_fe():
    i=R[np.bincount(u[R])[u[R]]>1]
    h=ids(u[i])
    H=incidence(h)
    z=np.column_stack([E[binid[i],1:]]+[x[ix[i]] for ix,parts in D.parts[::2] for x in parts]+[Y[i,0],play[i]])
    z-=((H@z)/np.bincount(h)[:,None])[h]
    old=read(root/'fixed_effects/results/PR_all_O1.json')
    q,_=linear(i,z[:,:-1],H.shape[0],'random')
    for col in ('beta','se'):np.testing.assert_allclose(q['one'][col],np.array(old[col])*100,atol=1e-6)
    z[:,-2]=z[:,-1]
    a,_=linear(i,z[:,:-1],H.shape[0],'random')
    a.update(original=q['one']['beta'],removed=len(R)-len(i))
    emit('C3',a)
def fe(i,m,key,old):
    z=np.column_stack([E[binid[i]]*m[i,None],Y[i,0],play[i]])
    _,_,graph=project(z,ids(u[i]),ids(v[i]))
    rank=ferank(graph)
    q,_=linear(i,z[:,:-1],rank,'taste',True)
    for col in ('beta','se'):np.testing.assert_allclose(q['one'][col],old[col],atol=1e-6)
    emit(key,q)
    if key=='linear':
        z[:,-2]=z[:,-1]
        emit('C4',linear(i,z[:,:-1],rank,'taste')[0])
def design(i,m,pool):
    if pool:
        base=pd.read_csv(P/'log_standard_4_08_to_4_21_pure.csv',usecols=['tab','user_id','is_click'])
        r=base[base.tab==1].groupby('user_id').is_click.agg(['sum','size'])
        A=logit(((r['sum']+2)/(r['size']+10)).reindex(u[i]).to_numpy())
    else:
        stats=np.load(fine/'cache/stats.npy')
        A=logit((stats[1,u[i]]+2)/(stats[0,u[i]]+10))
    idx=ids(v[:n])
    Q=logit((np.bincount(idx,Y[:n,0])[idx[i]]-Y[i,0]+2)/(np.bincount(idx)[idx[i]]+9))
    def dummy(k):return sparse.csr_matrix((np.ones(len(i)),(np.arange(len(i)),k)))
    B=dummy(binid[i])
    days=dummy(np.unique(np.load(fine/'cache/dates.npy')[i],return_inverse=True)[1].ravel())
    return sparse.hstack([B,B.multiply(m[i,None]),np.column_stack([A,Q]),days[:,1:]],format='csr')
def estimate(i,X,key,old,logistic=True):
    y=Y[i,0].astype(float)
    b=np.zeros(X.shape[1])
    for step in range(100):
        p=expit(X@b) if logistic else X@b
        w=p*(1-p) if logistic else np.ones(len(i))
        H=(X.T@X.multiply(w[:,None])).toarray()
        delta=np.linalg.solve(H,X.T@(y-p))
        if abs(delta).max()<1e-10:break
        b+=delta
    else:raise ArithmeticError
    inv=np.linalg.inv(H)
    L=np.eye(len(b))[10:20]*(1 if logistic else 100)
    q,_=infer(i,X,y-p,inv,len(b),L@b,L,'taste',True)
    for name,col in [('beta','b'),('se','se')]:np.testing.assert_allclose(q['one'][name],old[col],atol=1e-7)
    emit(key,q)
    if not logistic:return
    B=X[:,:10].T.tocsr()
    size=np.bincount(binid[i])
    f=(B@w)/size
    slopes=L@b
    ame=100*slopes*f
    J=100*(L*f[:,None]+(slopes/size)[:,None]*(B@X.multiply((w*(1-2*p))[:,None])).toarray())
    # Independent directional check, including nuisance coefficients.
    d=np.cos(np.arange(len(b))+.5)
    def effect(b):
        t=expit(X@b)
        return 100*(L@b)*(B@(t*(1-t)))/size
    err=max(abs((effect(b+1e-5*d)-effect(b-1e-5*d))/2e-5-J@d))
    assert err<1e-5
    np.testing.assert_allclose(ame,old['ame'],atol=1e-9,rtol=0)
    a,_=infer(i,X,y-p,inv,len(b),ame,J,'taste',True)
    a.update(archive_error=max(abs(ame-old['ame'])),gradient_error=err,groupN=size,parameters=len(b))
    emit('ame_'+key,a)
if __name__=='__main__':
    def want(k):return len(sys.argv)==1 or k in sys.argv
    if want('C3'):random_fe()
    m2=np.load(fine/'cache/M2.npy')
    i=prune(R[np.isfinite(M[R])])[0]
    j=prune(R[np.isfinite(m2[R])])[0]
    same=prune(R[np.isfinite(m2[R])&np.load(fine/'cache/oldok.npy')[R]])[0]
    np.testing.assert_array_equal(i,same)
    if want('first'):
        fe(i,M,'linear',ref['L1'])
        X=design(i,M,True)
        estimate(i,X,'logit',au['LL'])
        estimate(i,X,'LP',au['LP'],False)
        del X
    if want('fine'):
        fe(j,m2,'fine',ay['unrestricted_M2']['L1'])
        estimate(j,design(j,m2,False),'fineLL',ay['unrestricted_M2']['LL'])
    if want('same'):estimate(i,design(i,m2,False),'sameLL',ay['matched_M2']['LL'])