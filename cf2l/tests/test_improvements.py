import unittest
from unittest.mock import patch
import numpy as np
import cf2l
from cf2l.tests.reference import values


def sample(n=2000):
    rng = np.random.default_rng(20261224)
    x = rng.uniform(size=n)
    z = rng.normal(size=(n,2))
    return -(x-.5)**2+rng.normal(0,.01,n), x, z, np.arange(n)//10


class Improvements(unittest.TestCase):
    opts = dict(n_splits=3, cut='spline', learner='linear', seed=21)

    def test_inverted(self):
        r = cf2l.inverted_u_test(*sample(),**self.opts)
        self.assertEqual((r['verdict'],r['valid_splits'],r['hit']),('inverted_u',3,True))

    def test_not_shown(self):
        y,x,z,c = sample()
        r = cf2l.inverted_u_test(x+y*.01,x,z,c,**self.opts)
        self.assertEqual((r['verdict'],r['hit']),('not_shown',False))

    def test_small(self):
        for bounds in ('auto',(.2,.8)):
            r = cf2l.inverted_u_test(*sample(526),cut_range=bounds,**self.opts)
            self.assertEqual((r['verdict'],r['valid_splits'],r['p'],r['hit']),
                             ('undetermined',0,None,False))

    def test_median(self):
        def row(p,flag=None):
            return dict(left=dict(flag=flag),right=dict(flag=None),p=p,hit=p<.05)
        with patch('cf2l.core.segment_test',side_effect=[row(.01),row(.04),row(1,'degenerate')]):
            r = cf2l.inverted_u_test(*sample(),**self.opts)
        self.assertEqual((r['valid_splits'],r['p']),(2,.08))

    def test_cut_replay(self):
        args = sample()
        for method in ('pd','spline'):
            cfg = dict(self.opts,cut=method)
            a = values[method]
            b = cf2l.inverted_u_test(*args,**cfg,cut_range=(.2,.8))
            self.assertEqual(a,{k:b[k] for k in a})

    def test_peak_replay(self):
        cfg = dict(seed=21,learner='linear')
        a = values['peak']
        b = cf2l.peak_set(*sample(),**cfg,knots=3)
        self.assertEqual(b,dict(a,knots=3))

    def test_endpoints(self):
        for n,q in [(2000,220/1400),(12000,.05)]:
            y,x,z,c = sample(n)
            a,b = cf2l.split(c,rng=12)
            f = c[b]%4
            with patch('cf2l.core.spline_fit',return_value=(np.arange(100)[:,None],np.ones(1),None)):
                r = cf2l.inverted_u_test(y,x,z,c,1,'spline','linear',plans=[(a,b,f)],seed=21,cut_range='auto')
            self.assertEqual(r['splits'][0]['cut'],np.quantile(x[a],1-q))
            with patch('cf2l.core.spline_fit',return_value=(np.arange(100)[:,None],-np.ones(1),None)):
                r = cf2l.inverted_u_test(y,x,z,c,1,'spline','linear',plans=[(a,b,f)],seed=21,cut_range='auto')
            self.assertEqual(r['splits'][0]['cut'],np.quantile(x[a],q))

    def test_ties(self):
        y,x,z,c = sample()
        for xx in (np.round(3*x),np.ones(len(x))):
            for knots in (3,'cv'):
                p = cf2l.peak_set(y,xx,z,c,learner='linear',seed=21,n_draws=50,knots=knots)
                self.assertLessEqual(p['knots'],2)
                self.assertIn(p['point'],p['points'])
