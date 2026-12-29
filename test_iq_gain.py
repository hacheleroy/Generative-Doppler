import unittest
import numpy as np
from iq_gain import scores, shifts, evidence
from advective_iq import encode


class Gain(unittest.TestCase):
    def test_mask(self):
        F = np.array([[0.01, -0.11], [-0.01, -0.11]])
        rng = np.random.default_rng(42)
        u = rng.normal(size=(4, 9, 2, 8)) + 1j * rng.normal(size=(4, 9, 2, 8))
        a, v = evidence(u[..., :4], F, True)
        b, _, w = encode(u, F, True)
        np.testing.assert_allclose(a - a.max(1, keepdims=True), b, atol=1.0e-10)
        np.testing.assert_allclose(v, w)
        with self.assertRaises(ValueError):
            evidence(u, F, True)

    def test_alignment(self):
        a = np.eye(8) * 10
        v = np.eye(8)
        m = np.arange(8) % 3 != 0
        z, c, d, k = scores(a, v, v, m, np.zeros(8), 0, 0.1)
        for t in (z, c, d, k):
            np.testing.assert_allclose(t, 0, atol=1.0e-12)
        z, c, d, k = scores(a, v, v, m, np.zeros(8), 1, 0.1)
        self.assertTrue((z[:, 0] > z[:, 1]).all())
        self.assertTrue((c > 2.9).all())
        self.assertTrue((d > 0).all())

    def test_shift_rank(self):
        r = dict(n=2, shift_sum=[2, 1, -1], contrast=0, valid_diff=0, kl=0)
        s = shifts([r, r])
        self.assertEqual(s["count"], 9)
        self.assertAlmostEqual(s["rank"], 1 / 9)
        self.assertAlmostEqual(s["permuted"], 1 / 3)
