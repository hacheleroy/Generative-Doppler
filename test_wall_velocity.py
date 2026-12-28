import unittest
import numpy as np
from wall_velocity import inject, velocity, NYQ, fit_rotation


class WallVelocity(unittest.TestCase):
    def test_injected(self):
        m = np.zeros((20, 40), bool)
        m[4:16, 2:-2] = True
        v, b = inject(m, "LocalReversal", np.random.default_rng(42))
        self.assertTrue((v[5, 2:-2] * v[14, 2:-2] < 0).all())
        self.assertTrue(np.all(v[~m] == 0))
        signal = np.exp(1j * np.pi * v[..., None] * np.arange(4) / NYQ)
        np.testing.assert_allclose(velocity(signal, NYQ), v, atol=1e-12)

    def test_registration_sign(self):
        z, x = np.mgrid[:101, :101]
        t = np.arange(16) * 1e-4 * 52
        u = (x[..., None] - 47) * np.cos(t) + (z[..., None] - 41) * np.sin(t)
        v = (z[..., None] - 41) * np.cos(t) - (x[..., None] - 47) * np.sin(t)
        y = 3 + np.sin(0.5 * u) + np.cos(0.4 * v)
        self.assertAlmostEqual(fit_rotation(y)[2], 52, delta=0.1)
