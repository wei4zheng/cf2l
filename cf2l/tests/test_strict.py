"""Independent numerical checks for the strict criteria."""
import unittest
import numpy as np
from scipy.stats import t
from statsmodels.regression.linear_model import OLS
from cf2l.strict import strict_practice


class StrictTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(526)
        self.c = np.repeat(np.arange(60), 20)
        self.x = x = rng.random(len(self.c))
        self.z = z = rng.normal(size=(len(x), 2))
        self.X = np.column_stack((x, x*x, np.ones_like(x), z))
        e = rng.normal(size=len(x)) + rng.normal(size=60)[self.c]
        e -= self.X@np.linalg.lstsq(self.X, e, rcond=None)[0]
        self.linear = 2*x+z[:, 0]+.3*e
        self.y = self.linear-10*(x-.4)**2
        self.r = strict_practice(self.y, x, z, self.c)

    def fit(self, y):
        return OLS(y, self.X).fit(cov_type='cluster',
                                  cov_kwds=dict(groups=self.c, use_correction=True))

    def test_cluster(self):
        fit = self.fit(self.y)
        np.testing.assert_allclose(self.r['beta'], fit.params, atol=1e-12)
        np.testing.assert_allclose(self.r['se'], fit.bse, rtol=1e-10)

    def test_bounded(self):
        fit = self.fit(self.y)
        a, b = np.poly1d([2, 0]), np.poly1d([1])
        V = fit.cov_params()
        poly = (a*fit.params[1]+b*fit.params[0])**2 - (
            a*a*V[1,1]+a*(2*V[0,1])+b*V[0,0])*t.ppf(.975, 59)**2
        np.testing.assert_allclose(self.r['interval'], np.sort(poly.r))
        self.assertLess(poly(.5), 0)

    def test_weak(self):
        r = strict_practice(self.linear-.001*self.x**2, self.x, self.z, self.c)
        self.assertTrue(r['unbounded'])
        self.assertEqual(r['fieller_reason'], 'two_rays')
        self.assertIsNone(r['interval'])
        self.assertFalse(r['c'])
        for point, covered in [(0, False), (-1e6, True), (1e6, True)]:
            self.assertEqual(any(l <= point <= h for l,h in r['fieller_set']), covered)

    def test_hinge(self):
        x = self.x
        X = np.column_stack((np.ones_like(x), x, np.maximum(x-self.r['point'], 0), self.z))
        b = np.linalg.lstsq(X, self.y, rcond=None)[0]
        np.testing.assert_allclose(self.r['slopes'], [b[1], b[1]+b[2]])

    def test_peak(self):
        self.assertTrue(all(self.r[k] for k in ('S1','S2','S3','S4')))

    def test_linear(self):
        r = strict_practice(self.linear, self.x, self.z, self.c)
        self.assertFalse(any(r[k] for k in ('S1','S2','S3','S4')))
        self.assertEqual(r['d_reason'], 'outside_range')

    def test_small_side(self):
        p = np.sort(self.x)[8]
        y = self.linear-2*self.x-10*(self.x-p)**2
        r = strict_practice(y, self.x, self.z, self.c)
        self.assertFalse(r['d'])
        self.assertEqual(r['d_reason'], 'too_few_on_one_side')


if __name__ == '__main__':
    unittest.main()
