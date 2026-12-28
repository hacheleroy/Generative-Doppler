import unittest
import numpy as np
from blood_dynamics import objective, conditional, sample, features, TAGS, LAGS


class Dynamics(unittest.TestCase):
    def test_mask_gradient(self):
        rng = np.random.default_rng(42)
        mask = rng.random((8, 16)) > 0.4
        y = rng.normal(size=mask.shape) * mask
        x = np.array([0.3, 0.7, 0.2, 0.77])
        g = objective(x, y, mask)[1]
        diff = [
            (objective(x + h, y, mask)[0] - objective(x - h, y, mask)[0]) / 2e-6
            for h in np.eye(4) * 1e-6
        ]
        np.testing.assert_allclose(g, diff, atol=1.0e-6)

    def test_packet(self):
        with self.assertRaises(ValueError):
            features(np.ones((49, 9, 2, 5)))

    def test_conditional_and_samples(self):
        z = np.ones((49, 2))
        m = dict(
            mean=z,
            center=0.5 * z,
            var=[1.0, 2.0],
            corr=[0.7, -0.3],
            params=[[0.7, 1.0, 0.8, 0.1], [0.3, 0.8, 0.6, 0.3]],
            shuffled=[[0.2, 0.3, 0.2, 0.1]] * 2,
        )
        mu, c, _ = conditional(m, z, LAGS, "Learned")
        for tag in TAGS:
            a, b, _ = conditional(m, z, LAGS, tag)
            np.testing.assert_allclose(mu[0], a[0])
            np.testing.assert_allclose(c[:, 0, 0], b[:, 0, 0])
            self.assertGreater(np.linalg.eigvalsh(b).min(), -1e-10)
        d = sample(m, z, np.random.default_rng(13), 2000) - mu
        for i in range(2):
            np.testing.assert_allclose(
                np.cov(d[..., i].transpose(1, 0, 2).reshape(4, -1)), c[i], atol=0.025
            )

    def test_energy_mask(self):
        from blood_dynamics import energy

        valid = np.ones((16, 49), bool)
        valid[:, 0] = False
        y = np.zeros((16, 49, 2))
        values = [(np.zeros((4, 49, 2)), np.stack([np.eye(4)] * 2), np.ones(2))] * 16
        result = energy(values, dict(ok=valid, y=y))
        self.assertEqual(result["n"], 8 * 48)
        y[:, 0] = 1e6
        self.assertEqual(result, energy(values, dict(ok=valid, y=y)))
