import unittest
import numpy as np
from twente import frozen, optical, steering, rotate


class TwenteTest(unittest.TestCase):
    def test_motion_axes(self):
        a = np.random.default_rng(42).normal(size=(435, 646))
        z = np.stack([np.roll(a, (-2 * i, 4 * i), (0, 1)) for i in range(4)])
        r = optical(z, 0.004)
        self.assertEqual(r["valid"], 147)
        np.testing.assert_allclose(
            r["v"], np.array([4, -2]) * 0.03 / 340 / 0.004, atol=0.0002
        )

    def test_geometry(self):
        G = steering(3378378.0, 1509.6, 0.004)
        self.assertTrue(G[0, 0] > 0 > G[1, 0])
        np.testing.assert_allclose(G[:, 1], G[0, 1])
        np.testing.assert_allclose(
            np.linalg.norm(rotate(np.ones((529, 2))), axis=1), np.sqrt(2)
        )

    def test_prior(self):
        p = frozen()
        self.assertTrue((p > 0).all())
        self.assertAlmostEqual(p.sum(), 1.0)
