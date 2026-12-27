import unittest
import numpy as np
from joint_waterloo import design, draw, log_scores, blend, crps, spectrum


class Joint(unittest.TestCase):
    def test_split(self):
        rng = np.random.default_rng(7)
        y = rng.normal(size=(625, 4, 96)) + 1j * rng.normal(size=(625, 4, 96))
        g = rng.normal(size=(4, 2))

        def blocks():
            return design(y, y.mean(1), g)

        train, (x, z) = blocks()
        y[:, :, 68:] *= np.exp(1j * np.arange(28))
        a, (b, c) = blocks()
        for v, w in zip(train, a):
            np.testing.assert_array_equal(v, w)
        np.testing.assert_array_equal(x, b)
        self.assertGreater(abs(z - c).max(), 0.01)
        y[np.arange(625) % 25 >= 14, :, :64] = 0
        for v, w in zip(train, blocks()[0]):
            np.testing.assert_array_equal(v, w)

    def test_joint(self):
        w = np.log(np.full((3, 2), 0.5))
        m = np.zeros((3, 2, 28))
        s = m - 3
        y = np.zeros((3, 28))
        a, b = log_scores((w, m, s), y)
        np.testing.assert_allclose(a, b)
        m[:, 1] = 3
        a, b = log_scores((w, m, s), y)
        np.testing.assert_allclose(a - b, np.log(2))
        np.testing.assert_allclose(blend(a - b, 0.5), np.log(1.5))
        samples = draw((w, m, s), 1)
        self.assertGreater(np.corrcoef(samples[0, :, 0], samples[0, :, 2])[0, 1], 0.98)
        np.testing.assert_allclose(spectrum(samples[:, :, 2:]).sum(-1), 1.0)
        self.assertAlmostEqual(crps(np.array([[0, 1]]), np.array([0.0])), 0.25)
