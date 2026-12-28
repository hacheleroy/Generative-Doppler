import numpy as np
from injected_flow import inject, learn, separate, complex_noise


import unittest


class NumericalTests(unittest.TestCase):
    def test_conservation_and_equivariance(self):
        g = np.random.default_rng(42)
        t = complex_noise(g, (40, 4))
        x = t + inject(t, g, -10)
        net = learn(t, 27, steps=2)
        mean, (bg, b) = separate(net, x, g, 128)
        np.testing.assert_allclose(
            bg + b, np.broadcast_to(x[:, None], b.shape), atol=1e-12
        )
        factor = 1.5 - 2j
        np.testing.assert_allclose(
            separate(net, factor * x, g)[0], factor * mean, atol=1e-5
        )
        assert np.isfinite(mean).all() and np.mean(abs(b - mean[:, None]) ** 2) > 0
