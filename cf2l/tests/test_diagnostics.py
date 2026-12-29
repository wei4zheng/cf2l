import unittest
import numpy as np
from cf2l.ablation import ablation
from cf2l.core import inverted_u_test, partition, supported


class Diagnostics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        z = rng.normal(size=(1000, 2))
        x = z[:, 0] + rng.normal(size=len(z)) * .1
        self.data = (rng.normal(size=len(x)), x, z, np.arange(len(x))//10)

    def test_threshold_and_isolation(self):
        y,x,z,c = self.data
        plan = partition(c, np.random.default_rng(71))
        def fit(limit=.8):
            return inverted_u_test(y,x,z,c,1,'spline','linear',plans=[plan],
                                   seed=71,max_r2=limit,cut_range='auto')
        r = fit()
        self.assertEqual(r['reason'], 'r2_x_exceeds_max_r2')
        self.assertGreater(r['r2_x'], .95)
        self.assertIsNone(fit(r['r2_x'])['reason'])
        self.assertIsNone(fit(None)['reason'])
        y[plan[1]] = 0
        self.assertEqual(fit()['r2_x'], r['r2_x'])
        self.assertIsNone(fit(None)['reason'])

    def test_support(self):
        x = np.arange(600)
        c = x//10
        self.assertEqual(supported([218,219,379,380],x,c,c%4),[False,True,True,False])
        self.assertEqual(supported([219],x,c,c%2),[False])
        self.assertEqual(supported([219],x,x//30,(x//30)%4),[False])
        y,x,z,c = self.data
        r = inverted_u_test(y,np.ones_like(x),z,c,1,'spline','linear',seed=71,cut_range='auto')
        self.assertEqual((r['reason'],r['verdict']),('no_candidate','undetermined'))

    def test_ablation(self):
        self.assertEqual(ablation(*self.data,n_splits=1,seed=42)['split_cv'],
                         inverted_u_test(*self.data,1,'spline',seed=42))
        results = ablation(*self.data,n_splits=1,seed=42,cut_range='auto')
        self.assertEqual(results['split_cv'],inverted_u_test(*self.data,1,'spline',seed=42,cut_range='auto'))
        for name,r in results.items():
            s = r['splits'][0]
            n = s['left']['n'] + s['right']['n']
            self.assertEqual(n,700 if name.startswith('split') else 1000)
            self.assertGreaterEqual(min(s['left']['n'],s['right']['n']),220)
