import unittest
import numpy as np
from registered_flow import (
    empirical,
    features,
    register,
    positions,
    labels,
    score,
    SCALE,
    DT,
)


class Registration(unittest.TestCase):
    def test_geometry(self):
        x = np.array([225.0, 435.0])
        np.testing.assert_allclose(register(x, 75 - 0.021 * x)[1], 59.8)
        np.testing.assert_allclose(register(x, 405 + 0.002 * x)[1], 92.08)
        self.assertEqual(positions().shape, (49, 2))
        self.assertTrue((positions()[:, 0] < 0).all())

    def test_camera(self):
        a = np.random.default_rng(42).normal(size=(435, 646))
        im = np.stack([np.roll(a, (-i, 3 * i), (0, 1)) for i in range(4)])
        v, n = labels(im)
        self.assertTrue((n == 3).all())
        np.testing.assert_allclose(
            v.mean((0, 1)),
            np.array([3, -1 + 0.011 * 3]) * SCALE * 0.001 / DT,
            atol=0.0002,
        )

    def test_disjoint_packets(self):
        g = np.random.default_rng(7)
        x = g.normal(size=(49, 9, 2, 8)) + 1j * g.normal(size=(49, 9, 2, 8))
        a, _ = features(x, np.zeros(49), np.eye(2))
        x[..., 4:] *= 1j * np.arange(4)
        b, _ = features(x, np.zeros(49), np.eye(2))
        np.testing.assert_allclose(a[0], b[0])
        self.assertFalse(np.allclose(a[1], b[1]))

    def test_mixture(self):
        g = np.random.default_rng(61)
        x = g.normal(size=(80, 42))
        w, m, s = empirical(x, np.zeros((80, 2)), x[:5])
        np.testing.assert_allclose(w.sum(1), 1)
        a = score(np.zeros((5, 2)), w, m, s)
        self.assertEqual(a["rmse"], 0)
        self.assertEqual(a["coverage"], [1.0, 1.0])
