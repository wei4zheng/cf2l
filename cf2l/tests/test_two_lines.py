import unittest
import numpy as np
from cf2l import two_lines


class TwoLines(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1420)
        self.c = np.repeat(np.arange(40), 25)
        self.x = np.linspace(0, 1, len(self.c))
        z = rng.normal(size=(len(self.x), 4))
        self.z = (z-z.mean(0))/z.std(0)
        self.y = -(self.x-.36)**2 + self.z[:, 0] + rng.normal(0,.05,len(self.x))

    def test_snapshot(self):
        # Frozen two-lines output for the synthetic fixture above.
        a = two_lines(self.y, self.x, self.z, self.c)
        b = {'hit': True, 'cut': 0.36745105487400564, 't': [14.975772790829355, -15.444608833221416]}
        self.assertEqual(a['hit'], b['hit'])
        self.assertAlmostEqual(a['cut'], b['cut'], places=12)
        np.testing.assert_allclose(a['t'], b['t'], atol=1e-10, rtol=1e-10)

    def test_tied_maximum(self):
        self.x[-25:] = 1
        r = two_lines(10*self.x + .01*self.y, self.x, self.z, self.c)
        self.assertGreaterEqual(np.unique(self.x[self.x > r['cut']]).size, 3)

    def test_scale_and_constant(self):
        a = two_lines(self.y, self.x, self.z, self.c)
        self.z[:, 0] *= 1e6
        for z in (self.z, np.column_stack((self.z, np.ones(len(self.x))))):
            b = two_lines(self.y, self.x, z, self.c)
            self.assertEqual(a['hit'], b['hit'])
            self.assertAlmostEqual(a['cut'], b['cut'], places=12)

    def test_few_distinct(self):
        for k in (1,7):
            self.assertEqual(two_lines(self.y, self.c%k, self.z, self.c),
                             dict(hit=False, reason='too_few_distinct'))
