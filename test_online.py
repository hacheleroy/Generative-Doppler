import unittest
import numpy as np
from online_spectrum import split, adapt, descriptors
from water_vectors import estimate, vector


class Online(unittest.TestCase):
    def test_spectral_split(self):
        support, test = split()
        self.assertEqual((support.sum(), test.sum()), (550, 275))
        self.assertFalse((support & test).any())
        g = np.random.default_rng(42)
        y = g.normal(size=(1875, 32)) + 1j * g.normal(size=(1875, 32))
        s = g.dirichlet(np.ones(27), size=(1875, 16))
        a = adapt(y, s, descriptors(y[:, :4]))
        y[test, 4:] = 123
        np.testing.assert_allclose(a, adapt(y, s, descriptors(y[:, :4])))
        np.testing.assert_allclose(a.sum(-1), 1)

    def test_no_future(self):
        g = np.random.default_rng(47)
        y = g.normal(size=(625, 4, 96)) + 1j * g.normal(size=(625, 4, 96))
        G = g.normal(size=(4, 2))
        a = estimate(y, G)
        y[:, :, 68:] = 0
        y[np.arange(625) % 25 >= 11, :, :64] = 0
        b = estimate(y, G)
        for tag in ["Short", "Local", "Mean"]:
            np.testing.assert_allclose(a[tag], b[tag])

    def test_phase_to_velocity(self):
        G = np.array([[1.0, 2.0], [0, 2], [0, 2], [-1, 2]])
        v = np.array([[0.13, -0.06]])
        y = np.exp(1j * (v @ G.T)[..., None] * np.arange(4))
        np.testing.assert_allclose(vector(y, G), v)
