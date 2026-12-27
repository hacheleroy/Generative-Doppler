import unittest
import numpy as np
from directional import packet, signal, fit
from phase_coupling import harmonic, expected, sample, gains
from spectrum_flow import spectrum


class Projection(unittest.TestCase):
    G = np.array([[2.0, -12], [0, -12], [0, -12], [-2.0, -12]])

    def test_symmetry(self):
        g = self.G
        a = np.array([[0.6, 0.04]])
        b = a * [-1, 1]
        np.testing.assert_allclose(harmonic(a, g), harmonic(b, g))
        x = signal(a, g, 28)
        np.testing.assert_allclose(x[:, ::-1], signal(b, g, 28))
        self.assertGreater(np.linalg.norm(x - signal(b, g, 28)), 1)
        k = 3
        peak = signal(np.array([[0, -2 * np.pi * k / 28 / 12]]), g, 28)
        self.assertTrue((spectrum(peak).argmax(-1) == k - 1).all())

    def test_independence_and_centering(self):
        m = np.zeros((1, 2, 28))
        m[0, 0, 0] = 0.4
        params = (np.log([[0.4, 0.6]]), m, m - 3)
        v, p = sample(params, self.G, 0.1, 44, 5000)
        np.testing.assert_allclose(p.sum(-1), 1.0)
        np.testing.assert_allclose(
            harmonic(v, self.G).mean(1), expected(params, self.G), atol=0.02
        )
        self.assertAlmostEqual(gains(params, np.zeros((1, 28)), self.G, [0])[0, 0], 0)

    def test_disjoint_targets(self):
        rng = np.random.default_rng(31)
        a = rng.normal(size=(140, 4, 32)) + 1j * rng.normal(size=(140, 4, 32))

        def get():
            return packet(a, self.G, 0, slice(None), True)

        train = get()
        a[:, :, 20:] *= np.arange(12)
        x, v, z = get()
        np.testing.assert_array_equal(x, train[0])
        np.testing.assert_array_equal(v, train[1])
        self.assertGreater(abs(z - train[-1]).max(), 0.1)
        _, draw = fit(train, self.G)
        vel, p = draw(x, 1, 12)
        self.assertEqual(vel.shape, (140, 12, 2))
        self.assertEqual(p.shape, (140, 12, 4, 11))
        np.testing.assert_allclose(p.sum(-1), 1.0)
