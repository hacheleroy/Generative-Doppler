import unittest
import numpy as np
from scipy.stats import multivariate_t
from joint_paths import evaluate, fit, draw, scatter, DF


class Paths(unittest.TestCase):
    def test_masked_density(self):
        e = np.arange(8.0)[None]
        C = (np.eye(8) + 0.4)[None]
        m = np.array([[True, True, False, False, True, True, False, False]])
        target = -multivariate_t.logpdf(e[m], shape=np.eye(4) + 0.4, df=DF) / 4
        e[~m] = np.nan
        self.assertAlmostEqual(evaluate(e, C, m, True)["nll"], target)

    def test_joint_draw(self):
        C = (np.eye(8) + 0.3)[None]
        y = draw(C, np.random.default_rng(42), True, 40000)
        np.testing.assert_allclose(np.cov(y[:, 0].T), C[0] * DF / (DF - 2), atol=0.10)

    def test_shrinkage(self):
        S = fit([np.ones((10, 8)), np.zeros((20, 8))])
        self.assertGreater(np.linalg.eigvalsh(S).min(), 0.049)
        A = scatter(np.eye(8)[None], dict(S=S, scale=3.0), "Calibrated")
        np.testing.assert_allclose(A[0], 3 * S)

    def test_marginal_control(self):
        S = np.eye(8) + 0.3
        C = np.eye(8)[None] * 4
        a = scatter(C, dict(S=S), "Student")
        b = scatter(C, dict(S=S), "Diagonal")
        np.testing.assert_allclose(np.diag(a[0]), np.diag(b[0]))
        self.assertEqual(b[0, 0, 1], 0.0)
