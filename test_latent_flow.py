import unittest
import numpy as np
from latent_flow import fit, condition, draws, complex_noise, loglike, auc


class LatentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(4)
        cls.model = fit([complex_noise(rng, (16, 16)) for _ in range(4)])
        cls.x = complex_noise(rng, (3, 4))

    def test_sum(self):
        t, b = draws(self.x, self.model, np.random.default_rng(2))
        np.testing.assert_allclose(
            (t + b)[:, :, :4], np.broadcast_to(self.x[:, None], (3, 32, 4)), atol=1e-8
        )
        p, e, mt, mb = condition(self.x, self.model)
        np.testing.assert_allclose((mt + mb)[:, :4], self.x)
        np.testing.assert_allclose(p.sum(1), 1)
        self.assertTrue(np.all(e > 0))

    def test_invariance(self):
        a = condition(self.x, self.model)
        b = condition(self.x * (-3 + 2j), self.model)
        np.testing.assert_allclose(a[0], b[0], atol=1e-10)
        np.testing.assert_allclose(a[3] * (-3 + 2j), b[3], atol=1e-10)
        with self.assertRaises(ValueError):
            condition(self.x[:, :3], self.model)

    def test_likelihood(self):
        t, b = self.model[:2]
        e = loglike(self.x, t + b)[1]
        y = self.x[0]
        self.assertAlmostEqual(
            e[0, 4], (y.conj() @ np.linalg.solve((t + b)[4, :4, :4], y)).real
        )
        self.assertEqual(auc([1, 2], [0, 1]), 0.875)
