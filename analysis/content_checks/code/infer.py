import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python infer.py    Load cluster inference utilities.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logs import *
from scipy.special import stdtrit
play=np.load(cache/'play.npy')
mid=E[4:7].mean(0)
gainW=E[5]-E[[0,9]]
tasteW=mid-E[[0,9]]
def contrast(b,V,G,w):
    q=test(b,V,G,w)
    d,s,t=q['diff'],q['se'],q['t']
    q.update(ci=d+stdtrit(G-1,.975)*s*np.array([-1,1]),p2=2*stdtr(G-1,-abs(t)))
    return q
def summarize(b,V,G,kind):
    weights={'gain':gainW,'taste':tasteW,'random':[E[9]-E[0]]}[kind]
    tests=[contrast(b,V,G,w) for w in weights]
    if kind=='taste':holm(tests)
    else:
        for q in tests:q['passed']=bool(q['diff']>0 and q['p']<.025)
    return dict(beta=b,cov=V,se=np.sqrt(V.diagonal().clip(0)),df=G-1,tests=tests,passed=all(q['passed'] for q in tests))
def ids(x):return pd.factorize(x)[0].astype('int32')
def infer(i,X,res,inv,rank,b,L,kind,two=False):
    # L maps the entire slope vector to the reporting scale.
    c=ids(author[i])
    h=ids(u[i])
    N=len(i)
    def meat(g,keep=False):
        G=int(g.max())+1
        scale=G/(G-1)*(N-1)/(N-rank)
        Z=sparse.csr_matrix((res,(g,np.arange(N))))@X
        if sparse.issparse(Z):Z=Z.toarray()
        IF=Z@inv*np.sqrt(scale)
        return IF.T@IF,(IF@L.T if keep else None),G
    V,score,G=meat(h if kind=='taste' else c,True)
    a=dict(N=N,rank=rank,users=h.max()+1,creators=c.max()+1,videos=len(pd.unique(v[i])),one=summarize(b,L@V@L.T,G,kind))
    if two:
        V2,_,G2=meat(c if kind=='taste' else h)
        V3,_,G3=meat(ids(c.astype('int64')*(h.max()+1)+h))
        raw=V+V2-V3
        val,Q=np.linalg.eigh((raw+raw.T)/2)
        if val.min()<0:raw=(Q*val.clip(0))@Q.T
        a.update(two=summarize(b,L@raw@L.T,min(G,G2),kind),intersection=G3,negative=val[val<0])
    return a,score
def linear(i,z,fe,kind,two=False):
    X=z[:,:-1]
    gram=X.T@X
    rank=np.linalg.matrix_rank(gram,tol=np.linalg.norm(gram,2)*1e-12)
    inv=np.linalg.pinv(gram,rcond=1e-12,hermitian=True)
    L=np.eye(10,X.shape[1])*100 if kind=='taste' else np.vstack([np.zeros(X.shape[1]),np.eye(9,X.shape[1])*100])
    assert np.max(abs(L@inv@gram-L))<1e-6
    y=z[:,-1]
    b=inv@(X.T@y)
    return infer(i,X,y-X@b,inv,rank+fe,L@b,L,kind,two)
def ferank(graph):
    return sum(graph.shape)-connected_components(sparse.bmat([[None,graph],[graph.T,None]],format='csr'),directed=False,return_labels=False)
def emit(key,a):
    save(cache/(key+'.json'),a)
    print(key,a['N'],[(t['diff'],t['se'],t.get('holm',t['p'])) for t in a.get('two',a['one'])['tests']],a.get('negative'),flush=True)