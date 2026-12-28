import unittest
import numpy as np
from spatial_flow import features, patches, complex_noise, learn, distribution, add


class Spatial(unittest.TestCase):
    def test_neighbors(self):
        g = np.random.default_rng(501)
        x = complex_noise(g, (7, 8, 4))
        a = patches(x, np.ones((7, 8), bool))
        np.testing.assert_array_equal(a[:, 4], x[1:-1, 1:-1].reshape(-1, 4))
        z = a.copy()
        z[:, 0] *= 3
        self.assertTrue(features(a, 0)[0].equal(features(z, 0)[0]))
        self.assertFalse(features(a, 1)[0].equal(features(z, 1)[0]))

    def test_complex_gain(self):
        g = np.random.default_rng(8)
        x = complex_noise(g, (32, 9, 4))
        net = learn(x, 17, 2)[1]
        z = x + add(x, g, -10)
        p, v = distribution(net, z, 1)
        q, w = distribution(net, 2j * z, 1)
        np.testing.assert_allclose(q, 2j * p, atol=1e-5)
        np.testing.assert_allclose(w, 4 * v, atol=1e-5)
        self.assertTrue((w > 0).all())
