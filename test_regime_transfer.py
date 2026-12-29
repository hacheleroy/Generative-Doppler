import unittest
import numpy as np
from scipy.stats import multivariate_t
import torch
from regime_transfer import adapt, student, boundary


class Regime(unittest.TestCase):
    def test_constant(self):
        y = torch.randn(80, 2, dtype=torch.double)
        x = torch.zeros(80, 4, dtype=torch.double)
        mu, c = adapt(x, y, x[:5])
        torch.testing.assert_close(mu, y.mean(0).expand(5, 2))
        self.assertTrue((torch.linalg.eigvalsh(c) > 0).all())

    def test_predictive_density(self):
        torch.manual_seed(61)
        y = torch.randn(8, 2, dtype=torch.double)
        c = torch.tensor([[3.0, -1.0], [-1.0, 2.0]], dtype=torch.double)
        mu, half, nll = student((0 * y, c), y)
        np.testing.assert_allclose(
            -nll, multivariate_t.logpdf(y, shape=0.6 * c.numpy(), df=5)
        )
        self.assertTrue((half > 0).all())

    def test_distance_in_mm(self):
        z, x = np.mgrid[0:101, 0:101] * 0.0001
        mask, d = boundary(
            ((z > 0.003) & (z < 0.007)).astype(float), np.stack([x, 0 * z, z], 2)
        )
        self.assertTrue(mask[50, 50])
        self.assertAlmostEqual(d([[5, 5]])[0], 2.0, delta=0.35)
        self.assertEqual(d([[1, 5]])[0], 0.0)
