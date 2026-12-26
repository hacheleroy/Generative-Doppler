import unittest
import numpy as np
from transfer_calibration import (
    split,
    scale,
    logits,
    residuals,
    multiplier,
    calibrators,
)


class Calibration(unittest.TestCase):
    def setUp(self):
        self.p = np.random.default_rng(413).dirichlet(np.ones(27), size=(75, 96))

    def test_probability(self):
        np.testing.assert_allclose(scale(self.p, 1), self.p)
        q = scale(self.p, 1.4)
        np.testing.assert_allclose(q.sum(-1), 1)
        np.testing.assert_allclose(
            q[:, :, 0] / q[:, :, 1], self.p[:, :, 0] / self.p[:, :, 1]
        )
        np.testing.assert_allclose(
            q[:, :, 14] / q[:, :, 18], self.p[:, :, 14] / self.p[:, :, 18]
        )

    def test_scale(self):
        z = logits(self.p)
        expected = np.median(z, axis=1, keepdims=True)
        np.testing.assert_allclose(logits(scale(self.p, 2)), 2 * z - expected)

    def test_split(self):
        for name, n, k in [("Disk", 1653, 1), ("4 mm", 2480, 4), ("Mouse 11", 1875, 3)]:
            a, b = split(name, n)
            self.assertLess(a.stop, b.start)
            self.assertEqual(a.stop % k + b.start % k, 0)

    def test_transfer(self):
        data = {"4 mm": np.full(30, 5), "2 mm": np.full(30, 5), "Disk": np.ones(30)}
        self.assertEqual(calibrators("4 mm", data)["Transfer"], 1)
        self.assertEqual(calibrators("Disk", data)["Transfer"], 5)

    def test_rank(self):
        self.assertEqual(multiplier(np.arange(100)), 90)
        r = residuals(self.p, self.p[:, 0])
        self.assertTrue(np.all(np.isfinite(r)))
