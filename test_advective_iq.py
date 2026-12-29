import unittest
import numpy as np
from advective_iq import components, logprob, DT


class Advected(unittest.TestCase):
    def setUp(self):
        self.F = np.array([[0.01, -0.11], [-0.01, -0.11]])
        self.grid = np.array([[0, 0, 0.8], [0.75 / DT, 0, 0.8]])

    def test_motion(self):
        v, b, t = components(self.F, True, self.grid)
        np.testing.assert_allclose(v, self.grid[:, :2])
        self.assertGreater(abs(b[1, 0, 4, 0]), abs(b[1, 0, 3, 0]))
        self.assertAlmostEqual(b[1, 0, 4, 0].real, 0.8 * np.exp(-0.1))
        _, p, q = components(self.F, False, self.grid)
        np.testing.assert_allclose(p[0], b[0])
        np.testing.assert_allclose(t, q)
        self.assertTrue(np.all(np.linalg.eigvalsh(b + t) > -1e-10))

    def test_no_future(self):
        r = np.random.default_rng(42)
        x = r.normal(size=(2, 24, 3, 3)) + 1j * r.normal(size=(2, 24, 3, 3))
        from advective_iq import encode

        y = (
            x.transpose(2, 3, 1, 0)
            .reshape(3, 3, 8, 3, 2)
            .transpose(0, 1, 3, 4, 2)
            .reshape(3, 9, 2, 8)
        )
        a, b, _ = encode(y, self.F, True)
        y[..., 4:] *= 2
        c, d, _ = encode(y, self.F, True)
        np.testing.assert_allclose(a, c)
        self.assertGreater(np.linalg.norm(d - b), 1.0)

    def test_density(self):
        k = np.broadcast_to(np.eye(6), (2, 2, 6, 6))
        x = np.ones((2, 6, 5, 3), complex)
        np.testing.assert_allclose(logprob(k, x), -36 * (1 + np.log(np.pi)))
