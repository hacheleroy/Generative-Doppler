import unittest
import numpy as np
from teacher_abstention import Select, distill


class Abstain(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(42)
        self.data = {
            p: [
                (
                    self.r.normal(size=(30, 3, 2)),
                    self.r.normal(size=(30, 12)),
                    self.r.normal(size=(30, 2)),
                )
                for _ in range(2)
            ]
            for p in range(3)
        }
        self.net = Select(self.data)

    def test_novel_batch(self):
        v, x, _ = self.data[1][0]
        x = x.copy()
        x[:20] += 1.0e3
        pred, _, active = self.net.predict(v, x)
        np.testing.assert_array_equal(pred["Selective"], v[:, 0])
        self.assertFalse(active.any())
        self.assertFalse(self.net.history[-1]["batch"])

    def test_one_outlier(self):
        v, x, _ = self.data[1][0]
        self.net.batch = np.inf
        x = x.copy()
        x[0] += 1.0e3
        pred, _, active = self.net.predict(v, x)
        np.testing.assert_array_equal(pred["Selective"][0], v[0, 0])
        self.assertFalse(active[0])
        self.assertTrue(active[1:].any())

    def test_late_echoes(self):
        u = self.r.normal(size=(625, 2, 96)) + 1j * self.r.normal(size=(625, 2, 96))
        F = np.diag([0.01, 0.03])
        a = distill(self.net, u, F)[0]
        u[..., 68:80] = 0
        u[..., 84:] = 0
        b = distill(self.net, u, F)[0]
        for x, y in zip(a, b):
            for k in x:
                for v, w in zip(x[k], y[k]):
                    np.testing.assert_allclose(v, w)
