"""Instrumental variables and fixed-effect score models."""
import sys
from pathlib import Path
if __name__ == "__main__" and Path(__file__).name == 'estimate.py':
    print('Instrumental variables and fixed-effect score models.\nHelper module. See the analysis commands for the entry point.')
    raise SystemExit(0)
_module = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(_module.parents[1])]
from scipy.sparse.csgraph import connected_components
def solve(M,b,labels):
    from scipy.linalg import qr
    _,R,piv=qr(M,pivoting=True)
    rank=np.linalg.matrix_rank(M)
    if rank<len(M):raise ValueError('insufficient_rank '+str([labels[j] for j in piv[rank:]]))
    return np.linalg.solve(M,b)
def covar(x,y,b,c,H):
    nc=connected_components(sparse.bmat([[None,H],[H.T,None]],format='csr'),directed=False,return_labels=False)
    G=c.max()+1
    sc=(incidence(c)@(x*(y-x@b)[:,None]))@np.linalg.inv(x.T@x)
    return sc.T@sc*(G/(G-1)*(len(x)-1)/(len(x)-sum(H.shape)+nc-len(b))),G
def holm(p):
    a=np.argsort(p)
    return np.minimum(1,np.maximum.accumulate(np.array(p)[a]*[2,1]))[a.argsort()]
def gap(b):return b[6]-b[[1,10]]
def pair(b):return b[4:7].mean()-b[[0,9]]
def level(b):return b[0]+b[[1,6,10]]
def gain(b):return np.r_[b[9],0.,b[:9]]
def corr(s,g):
    return np.array([np.corrcoef(x.T)[0,1] for x in [s]+[s[g==j] for j in range(10)]])
def evaluate(i,s,h,freq=None,stage=False,truth=None):
    out={}
    idx=np.arange(len(i))
    if freq is not None:idx=np.repeat(idx,freq[au[i]])
    l,a,b=prune(idx,u[i],v[i])
    ix=i[l]
    X=design(k[ix],~r[ix],t[ix])
    z=np.column_stack([X,y[ix]])
    del X
    _,_,H=project(z,a,b)
    X=z[:,:13];Y=z[:,13]
    inv=solve(X.T@X,np.eye(13),['interaction'+str(j) for j in range(2,11)]+['algorithm','sin','cos','weekend'])
    bg=inv@(X.T@Y)
    g=gain(bg)*100
    out.update(N=len(l),g=g,gcontrast=gap(g))
    if freq is None:
        V,G=covar(X,Y,bg,pd.factorize(au[ix])[0],H)
        L=np.eye(13)[[9,*range(9),4,4]]
        L[-1,8]=-1
        se=np.sqrt(np.diag(L@V@L.T))*100
        stat=L@bg*100/se
        out.update(G0creator=G,G0clusterSE=se,G0t=stat,G0p=stdtr(G-1,-stat),G0correction=holm(stdtr(G-1,-stat[-2:])))
    if stage:res['first_draw']=out;emit('first_draw G0')
    w,c,d=prune(idx[r[i[idx]]],u[i],v[i])
    ir=i[w];K=k[ir]
    ab=s[w,1:].copy()
    ri=idx[r[i[idx]]];out.update(Nrandom=len(w),correlation=corr(s[ri,1:],k[i[ri]]))
    project(ab,c,d)
    out.update(partial_correlation=corr(ab,K))
    if stage:emit('first_reliability')
    F=np.eye(10)[K]
    z1=np.column_stack([y[ir]]+[F*s[w,j,None] for j in range(3)]+[box(K,h[w])])
    _,_,graph=project(z1,c,d)
    YR=z1[:,0];O,A,Bi=z1[:,1:11],z1[:,11:21],z1[:,21:31];D=z1[:,31:]
    names=lambda key:[key+str(j+1) for j in range(10)]
    bo=solve(O.T@O,O.T@YR,names('O'))
    ba=solve(Bi.T@A,Bi.T@YR,names('A'))
    bb=solve(A.T@Bi,A.T@YR,names('B'))
    theta=solve(D.T@D,D.T@YR,['G%dbin%d'%(j+1,q+2) for j in range(10) for q in range(11)])
    tab=np.column_stack([np.zeros(10),theta.reshape(10,11)])
    xx=O.sum(1)[:,None]
    bp=(xx.T@YR)/(xx.T@xx)[0,0]
    V,_=covar(xx,YR,bp,c,graph)
    iv=(ba+bb)*50
    out.update(pooled=bp[0]*100,t=bp[0]/np.sqrt(V[0,0]),ordinary=bo*100,AB=ba*100,BA=bb*100,IV=iv,IVcontrast=pair(iv),binned=tab*100)
    del z1,YR,O,A,Bi,D
    if stage:emit('first_leverage')
    K=k[ix];score=s[l]
    io=score[:,0]*bo[K]
    indices=[score[:,0],score[:,1]*ba[K],score[:,2]*bb[K],io,tab[K,h[l]]]
    if stage or truth is not None:indices.append(y[ix]-io)
    if truth is not None:indices.append(truth[l])
    M=np.column_stack(indices)
    project(M,a,b)
    coef=(inv@(X.T@M)).T
    delta=coef[0,9]+np.r_[0.,coef[0,:9]]
    cell=k[i[idx]]+10*(~r[i[idx]])
    n=np.bincount(cell)
    means=np.bincount(cell,s[idx,0])/n
    top=np.array([np.bincount(cell,(h[idx]==j).astype(float),minlength=20)/n for j in [9,10,11]]).T
    ext=s[idx,0]>s[idx[r[i[idx]]],0].max()
    out.update(accuracy=delta,accuracycontrast=pair(delta),raw=means[10:]-means[:10],top_three_bins=np.c_[top,top.sum(1)],extrapolation=np.bincount(cell,ext.astype(float))[10:]/n[10:],total_extrapolation=ext.sum()/n[10:].sum())
    if stage:emit('first_accuracy')
    for name,beta in zip(['IV','O','B'],[(coef[1]+coef[2])/2,coef[3],coef[4]]):
        e=gain(beta)*100
        out['e'+name]=e
        out['share'+name]=np.r_[gap(e)/gap(g),level(e)/level(g)]
    if stage or truth is not None:out['identity_error']=abs(coef[5]-bg+coef[3]).max()*100
    if truth is not None:out['truee']=gain(coef[6])*100
    return out
def sim():
    global u,v,k,y,t,r,au,B
    gen=rng(20271228)
    N=400000
    u=gen.integers(2000,size=N);v=gen.integers(400,size=N)
    k=v//40;r=np.arange(N)<N//2;au=v//2;B=200
    t=gen.normal(size=(N,3))
    beta=np.array([.08,.12,.14,.15,.16,.17,.165,.155,.145,.135])
    m=gen.uniform(-1,1,N)+(~r)*np.where(k==0,.05,1.2)
    truth=beta[k]*m
    prob=.485+gen.uniform(-.04,.04,2000)[u]+gen.uniform(-.04,.04,400)[v]+truth
    assert prob.min()>0 and prob.max()<1
    y=(gen.random(N)<prob).astype(float)
    ab=m[:,None]+gen.normal(0,.42,(N,2))
    s=np.c_[ab.mean(1),ab];h=bins(s,r)
    x=evaluate(np.arange(N),s,h,truth=truth)
    boot=evaluate(np.arange(N),s,h,np.bincount(gen.integers(B,size=B),minlength=B))
    er=abs(x['IV']/(beta*100)-1).mean()
    ee=abs(x['eIV'][2:]/x['truee'][2:]-1).mean()
    ans=dict(viewer=2000,video=400,N=N,truth=beta*100,ordinary=x['ordinary'],IV=x['IV'],truee=x['truee'],e=x['eIV'],leverage_error=er,exponent_error=ee,identity_error=x['identity_error'],bootstrapN=boot['N'],passed=bool(er<.05 and ee<.1 and x['ordinary'].mean()<beta.mean()*100 and x['identity_error']<1e-8))
    print(dump(ans),flush=True)
    return ans
