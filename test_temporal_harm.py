import unittest
import numpy as np
from temporal_harm import Risk, temporal, half, distill, harm


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(42)
        self.F = np.diag([0.01, 0.03])
        self.u = self.r.normal(size=(30, 9, 2, 32)) + 1j * self.r.normal(
            size=(30, 9, 2, 32)
        )

    def test_disjoint(self):
        u = self.u
        v = half(u[..., :16], self.F)
        t = temporal(u, self.F)
        x = np.concatenate([u[..., 16:], u[..., :16]], -1)
        np.testing.assert_allclose(temporal(x, self.F), t)
        u[..., 16:] = u[..., :16]
        np.testing.assert_allclose(half(u[..., :16], self.F), v)
        np.testing.assert_allclose(temporal(u, self.F)[:, :4], 0, atol=1.0e-10)

    def test_direction(self):
        v = np.zeros((3, 3, 2))
        np.testing.assert_array_equal(
            harm(v, np.ones((3, 2)), np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 1.1]])),
            [False, False, True],
        )

    def test_no_late_leak(self):
        data = {
            j: tuple(
                self.r.normal(size=(40, *sh)) for sh in [(3, 2), (12,), (2,), (8,)]
            )
            for j in range(3)
        }
        net = Risk(data)
        u = self.r.normal(size=(625, 2, 96)) + 1j * self.r.normal(size=(625, 2, 96))
        a, p = distill(net, u, self.F)
        self.assertTrue(np.all((np.array(p) >= 0) & (np.array(p) <= 1)))
        u[..., 68:80] = 0
        u[..., 84:] = 0
        b, q = distill(net, u, self.F)
        np.testing.assert_allclose(p, q)
        for x, y in zip(a, b):
            for k in x:
                for v, w in zip(x[k], y[k]):
                    np.testing.assert_allclose(v, w)
