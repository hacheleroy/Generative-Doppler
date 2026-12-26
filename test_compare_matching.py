import unittest
import numpy as np
import torch
from compare_matching import Velocity, generate, integrate, calibration
from spectrum_flow import spectrum


class Checks(unittest.TestCase):
    def test_midpoint(self):
        z = torch.randn(5, 26)
        q = integrate(lambda x, t, c: t.expand_as(x), z, None, 6)
        torch.testing.assert_close(q, z + 0.5)

    def test_normalization(self):
        x = np.ones((5, 65))
        p = generate(Velocity(), x, np.random.default_rng(42), 10, 3)
        self.assertTrue(np.all(p > 0))
        np.testing.assert_allclose(p.sum(-1), 1)

    def test_zero_field(self):
        m = Velocity()
        for p in m.parameters():
            p.data.zero_()
        x = np.ones((3, 65))
        z = np.random.default_rng(7).normal(size=(3, 8, 26)).astype("f")
        np.testing.assert_allclose(
            generate(m, x, np.random.default_rng(7), 8), spectrum(z)
        )

    def test_calibration(self):
        p = np.eye(27)[[0, 20]]
        samples = np.repeat(p[:, None], 10, axis=1)
        r = calibration(samples, p)
        self.assertEqual(r["interval_score"], 0)
        self.assertEqual(r["coverage90"], 1)
        self.assertAlmostEqual(calibration(samples, p[::-1])["interval_score"], 20)
