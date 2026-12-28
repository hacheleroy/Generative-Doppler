import unittest
import numpy as np
from regime_dynamics import basis, loss, predict, regime, bd, energy


class Regime(unittest.TestCase):
    def test_gradient(self):
        g = np.random.default_rng(83)
        args = (
            basis(g.normal(size=16), np.arange(16) % 8),
            g.normal(size=16),
            g.normal(size=16),
        )
        p = g.normal(size=12) * 0.15
        num = [
            (loss(p + h, *args)[0] - loss(p - h, *args)[0]) / 2e-6
            for h in np.eye(12) * 1e-6
        ]
        np.testing.assert_allclose(num, loss(p, *args)[1], atol=1e-7)

    def test_four_only(self):
        g = np.random.default_rng(86)
        u = g.normal(size=(49, 9, 2, 4)) + 1j * g.normal(size=(49, 9, 2, 4))
        x = regime(bd.features(u)["x"])
        self.assertTrue(0 < x[0] < 1)
        np.testing.assert_allclose(regime(bd.features(2j * u)["x"]), x)
        with self.assertRaises(ValueError):
            bd.features(np.repeat(u, 2, -1))

    def test_path(self):
        z = np.ones((49, 2))
        m = dict(
            mean=z,
            center=0.5 * z,
            var=[1.0, 2.0],
            corr=[0.7, -0.3],
            params=[[0.7, 1.0, 0.8, 0.1], [0.3, 0.8, 0.6, 0.3]],
        )
        model = dict(
            center=0.25,
            sd=0.1,
            scale=[1.0, 2.0],
            weights=np.arange(24).reshape(2, 12) * 0.01,
        )
        a, C, n = predict(m, model, z, 0.17)
        b, D, _ = predict(m, model, z, 0.48)
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(C[:, 0, 0], D[:, 0, 0])
        self.assertGreater(np.linalg.eigvalsh(C).min(), 0.0)
        self.assertGreater(np.linalg.norm(a - b), 0.0)
        row = dict(ok=np.ones((16, 49), bool), y=np.zeros((16, 49, 2)))
        q = [(a, C, n)] * 16
        self.assertAlmostEqual(bd.energy(q, row)["score"], energy(q, row)["score"])
