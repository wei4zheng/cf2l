import sys
from pathlib import Path
if __name__ == "__main__" and "--help" in sys.argv:
    print("Usage: python check_more.py    Check topic slopes and Holm adjustments.")
    raise SystemExit(0)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import *
# Explicit topic slopes as a cross-check on the joint absorption and creator scores.
from gain import cat
i,h,d=prune(both)
z=pdesign(i,[0])
g=ids(cat[i])
T=np.eye(g.max()+1)[g,1:]*(i>=n)[:,None]
z=np.column_stack([z[:,:-1],T,z[:,-1]])
del T
_,_,graph=project(z,h,d)
a,score=linear(i,z,ferank(graph),'gain',True)
del z,score
ref1=read(cache/'A1.json')
errors={k:max(np.max(abs(np.array(a[k][col])-ref1[k][col])) for col in ['beta','se','cov']) for k in ('one','two')}
print('Explicit check',errors,a['negative'])
assert max(errors.values())<1e-7
checks=dict(A1=errors)
# Table D3 also reports a separate four-outcome family for each endpoint.
for name,rows in [('base',both),('cap',np.r_[cap(r),cap(S)])]:
    i,h,d=prune(rows)
    z=pdesign(i,[0,1,3,5])
    _,_,graph=project(z,h,d)
    fits=[read(cache/(name+'.json'))]
    for col in range(14,17):
        z[:,13]=z[:,col]
        fits.append(linear(i,z[:,:14],ferank(graph),'gain',True)[0])
    checks[name]={}
    for kind in ('one','two'):
        tests=[]
        for j in (0,1):
            family=[q[kind]['tests'][j] for q in fits]
            holm(family)
            tests.append(family[0]['holm'])
        if kind=='one':
            old=ref['all' if name=='base' else 'cap']['results']['O1']
            np.testing.assert_allclose(tests,[old[t]['holm'] for t in ['six1','six10']],atol=1e-10)
        checks[name][kind]=tests
    print(name,checks[name])
save(cache/'crosscheck.json',checks)