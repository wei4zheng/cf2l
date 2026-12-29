import os
import sys
import unittest
from pathlib import Path

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
sys.modules['rich']=None
from cf2l.tests.reference import values
from scipy.special import ndtr
import numpy as np
cl=np.repeat(np.arange(100),20)
ids=np.arange(2000)
def data(g,i):
    rng=np.random.default_rng([20261222,i,g])
    u=rng.normal(0,.3,100)
    z=rng.normal(size=(2000,10))@np.linalg.cholesky(.3**np.abs(np.subtract.outer(np.arange(10),np.arange(10)))).T
    a,b,c,d,e,f,h,j=z.T[:8]
    q=.6*np.sin(a)+.4*(b*b-1)+.3*c*d
    w=q+rng.normal(0,.6,2000)
    x=ndtr((w-w.mean())/w.std())
    m=.5*a+.5*e*e-.5*f*h+.3*abs(j)
    if g>=6: m-=(5 if g==8 else 2)*(ndtr((q-w.mean())/w.std())-.5)**2
    v=[None,-(x-.5)**2,x*np.exp(-4*x),np.log1p(8*x),np.minimum(x,.4),x,x,0,0][g]
    y=m+u[cl]+rng.normal(size=2000)
    if g<7: y+=.25*v/v.std()
    return x,y,z,rng


from statsmodels.regression.linear_model import OLS
import cf2l as cf
from cf2l.core import partition, fold_ids, residual


class Methods(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        c = np.repeat(np.arange(60),np.tile([19,21],30)).astype(str)
        z = rng.normal(size=(len(c),3))
        x = rng.uniform(size=len(c))
        y = -(x-.5)**2 + .1*z[:,0] + rng.normal(0,.01,len(c))
        self.args = y,x,z,c

    def test_replay(self):
        old = values
        errors = []
        for g in (1,4,7):
            for i in range(2):
                x,y,z,_ = data(g,i)
                r = cf.inverted_u_test(y,x,z,cl,3,cut='pd',learner='shallow',seed=[20261222,i,g,2],cut_range=(.2,.8))
                for a,b in zip(r['splits'],old[g,i]['splits']):
                    errors.append(abs(a['cut']-b['c']))
                    for k,v in zip(('left','right'),b['t']):
                        errors.append(abs(a[k]['t_raw']-v))
        print('Maximum replay error',max(errors),flush=True)
        self.assertLess(max(errors),1e-8)

    def test_partition(self):
        y,x,z,c = self.args
        rng = np.random.default_rng(55)
        a,b = cf.split(c,rng=rng)
        self.assertFalse(set(c[a]) & set(c[b]))
        for idx,k in ((a,3),(b,4),(np.arange(len(c)),5)):
            f = fold_ids(c[idx],k,rng)
            for j in range(k):
                self.assertFalse(set(c[idx][f==j]) & set(c[idx][f!=j]))

    def test_isolation(self):
        y,x,z,c = self.args
        plan = partition(c,np.random.default_rng(1))
        def fit(bounds):
            return cf.inverted_u_test(y,x,z,c,1,('pd','spline'),plans=[plan],
                                      rngs=[np.random.default_rng(5)],cut_range=bounds)
        choices = ((.2,.8),'auto')
        before = [fit(b) for b in choices]
        y[plan[1]] = np.random.default_rng(3).normal(size=len(plan[1]))
        for r,s in zip(before,[fit(b) for b in choices]):
            for m in r:
                for k in ('cut','learners','mse'):
                    self.assertEqual(r[m]['splits'][0][k],s[m]['splits'][0][k])

    def test_cr0(self):
        y,x,z,c = self.args
        f = fold_ids(c,5,np.random.default_rng(4))
        r = cf.test_at(*self.args,.5,learner='linear',folds=f)
        for k,v in [('left',x<=.5),('right',x>.5)]:
            a,b = [residual(z[v],w[v],f[v],'linear') for w in (y,x)]
            fit = OLS(a,b).fit(cov_type='cluster',cov_kwds=dict(groups=c[v],use_correction=False))
            self.assertAlmostEqual(fit.bse[0],r[k]['se'],12)
            self.assertAlmostEqual(fit.tvalues[0]*np.sqrt(59/60),r[k]['t'],10)

    def test_quadratic_cr1(self):
        y,x,z,c = self.args
        d = np.column_stack((x,x*x,np.ones(len(x)),z))
        fit = OLS(y,d).fit(cov_type='cluster',cov_kwds=dict(groups=c,use_correction=True))
        q = cf.quadratic(*self.args)
        np.testing.assert_allclose(q['beta'],fit.params,atol=1e-12)
        np.testing.assert_allclose(q['se'],fit.bse,atol=1e-12)

    def test_scale(self):
        y,x,z,c = self.args
        a,b = [cf.test_at(m*y,x,z,c,.5,seed=4,learner='linear') for m in (1,2)]
        for k in ('left','right'):
            self.assertAlmostEqual(2*a[k]['slope'],b[k]['slope'])
            self.assertAlmostEqual(a[k]['t'],b[k]['t'])

    def test_repeat_parallel(self):
        def run(j):
            return cf.inverted_u_test(*self.args,4,cut='spline',learner='linear',seed=18,n_jobs=j)
        a = run(1)
        self.assertEqual(a,run(1))
        self.assertEqual(a,run(4))

    def test_peak(self):
        y,x,z,c = self.args
        for w,right in [(y,False),(y+(x-.5)**2+x,True)]:
            p = cf.peak_set(w,x,z,c,seed=21,learner='linear')
            self.assertIn(p['point'],p['points'])
            self.assertEqual(p['right'],right)
            self.assertEqual(p['interior'],not right)

    def test_missing(self):
        self.args[2][0,0] = np.nan
        with self.assertRaisesRegex(ValueError,'Z.*missing'):
            cf.inverted_u_test(*self.args)

    def test_small(self):
        r = cf.test_at(*self.args,.01,learner='linear',seed=0)
        self.assertEqual(r['left']['p'],1)
        self.assertEqual(r['left']['flag'],'insufficient')
