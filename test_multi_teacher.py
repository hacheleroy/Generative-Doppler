import unittest
import numpy as np
from multi_teacher import Repeats, fit, predict


class Repeated(unittest.TestCase):
    def test_model(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(1, 5000, 1, 2)) * 100
        e = rng.normal(size=(2, 5000, 3, 2)) * 40
        z = v + e + np.array([0, 5, -10])[None, None, :, None]
        net = Repeats(z)
        np.testing.assert_allclose(net.R, 1600 * np.eye(6), atol=130)
        self.assertTrue(np.all(np.linalg.eigvalsh(net.C) > 0))
        self.assertLess(np.mean((net.estimate(z[0]) - v[0, :, 0]) ** 2), np.mean(e**2))

    def test_bias_ambiguity(self):
        rng = np.random.default_rng(41)
        z = rng.normal(size=(2, 50, 3, 2))
        shift = np.array([90.0, 30.0])
        a, b = Repeats(z), Repeats(z + shift)
        np.testing.assert_allclose(a.C, b.C, atol=1e-10)
        np.testing.assert_allclose(a.estimate(z[0]) + shift, b.estimate(z[0] + shift))

    def test_temporal_budget(self):
        rng = np.random.default_rng(4)
        u = rng.normal(size=(625, 2, 96)) + 1j * rng.normal(size=(625, 2, 96))
        F = np.eye(2) * 0.01
        with self.assertRaises(ValueError):
            fit(u, F)
        a = predict(u, F)[0]
        u[..., 68:80] = 0
        u[..., 84:] = 0
        b = predict(u, F)[0]
        for p, q in zip(a, b):
            for name in p:
                for x, y in zip(p[name], q[name]):
                    np.testing.assert_allclose(x, y)
