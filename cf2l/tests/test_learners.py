import math
import unittest
import numpy as np
import cf2l
from cf2l.learners import residual, select, LEGACY
from cf2l.tests.reference import values


class Learners(unittest.TestCase):
    def compare_content(self, expected, actual):
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                self.compare_content(expected[key], actual[key])
        elif isinstance(expected, (tuple, list)):
            self.assertIsInstance(actual, type(expected))
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.compare_content(left, right)
        elif isinstance(expected, (float, np.floating)):
            self.assertIsInstance(actual, (float, np.floating))
            self.assertTrue(math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10),
                            (expected, actual))
        elif isinstance(expected, (int, np.integer)) and not isinstance(expected, (bool, np.bool_)):
            self.assertIsInstance(actual, (int, np.integer))
            self.assertNotIsInstance(actual, (bool, np.bool_))
            self.assertEqual(expected, actual)
        else:
            self.assertEqual(isinstance(expected, (bool, np.bool_)),
                             isinstance(actual, (bool, np.bool_)))
            self.assertEqual(expected, actual)

    def test_legacy(self):
        for seed in (17, 31, 89):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                z = rng.normal(size=(1200, 4))
                x = z[:, 0] + rng.normal(size=len(z))
                y = z[:, 1]**2 - x**2 + rng.normal(size=len(z))
                args = y, x, z, np.arange(len(z))//12
                opts = dict(seed=seed, n_splits=2, cut=('pd', 'spline'))
                a = values[seed]
                b = cf2l.inverted_u_test(*args, learner='cv_legacy', **opts)
                self.compare_content(a, b)

    def test_quadratic_oof(self):
        rng = np.random.default_rng(8)
        z = rng.normal(size=(3000, 5))
        y = z[:, 0]*z[:, 1]+z[:, 2]**2+rng.normal(0, .3, len(z))
        for name in ('quadratic', 'quadratic+shallow'):
            err = residual(z, y, np.arange(len(z))//10 % 5, name)
            self.assertAlmostEqual(np.mean(err**2), .09, delta=.009)

    def test_wide(self):
        rng = np.random.default_rng(43)
        z = rng.normal(size=(300, 61))
        name, errors = select(z, z[:, 0]**2, np.arange(len(z))//5, 3, rng)
        self.assertEqual(tuple(errors), LEGACY)
        self.assertIn(name, LEGACY)
