import unittest
import numpy as np
from mixture_shift import (
    interval,
    moment,
    multimodal,
    nll,
    predict,
    residual_mix,
    novelty,
    inputs,
    features,
)


class Mixture(unittest.TestCase):
    def test_moments_and_modes(self):
        w = np.array([[0.5, 0.5]])
        m = np.array([[[-4.0, 0.0], [4.0, 0.0]]])
        s = np.ones_like(m)
        _, a, b = moment(w, m, s)
        np.testing.assert_allclose(a, 0.0)
        np.testing.assert_allclose(b**2, [[[17, 1]]])
        self.assertEqual(multimodal(w, m, s), [1.0, 0.0])
        lo, hi = interval(w, m, s)
        np.testing.assert_allclose(lo, -hi, atol=1.0e-7)
        self.assertAlmostEqual(hi[0, 1], 1.281551566, places=6)

    def test_condition(self):
        c = np.eye(3)
        c[0, 1] = c[1, 0] = 0.6
        w, m, s = predict(
            (np.zeros(3), np.ones(3), np.ones(1), np.zeros((1, 3)), c[None]),
            np.array([[2.0]]),
        )
        np.testing.assert_allclose(m, [[[1.2, 0]]])
        np.testing.assert_allclose(s, [[[0.8, 1.0]]])
        np.testing.assert_allclose(w, 1.0)

    def test_no_shift(self):
        m = np.ones((2, 2))
        w, a, b = residual_mix(
            m,
            m,
            np.array([0.99, 2.0]),
            np.array([[[1.0, 0.0], [1.0, 1.0]], [[-1.0, 0.0], [1.0, 1.0]]]),
        )
        np.testing.assert_allclose(w, [[1.0, 0.0, 0.0], [0.5, 0.25, 0.25]])
        np.testing.assert_allclose(nll(w, a, b, m)[0], 0.5 * np.log(2 * np.pi))

    def test_packet(self):
        with self.assertRaises(ValueError):
            features(np.ones((49, 9, 2, 5)))
        g, x = inputs(features(np.ones((49, 9, 2, 4), complex))["x"])
        self.assertEqual(x.shape, (1, 49, 8))
        ref = (np.zeros((6, 3)), np.ones(3), 1.0)
        self.assertGreater(novelty(ref, g + 10)[0], novelty(ref, g)[0])
